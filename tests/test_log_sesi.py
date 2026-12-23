"""Log waktu sesi layanan inferensi (lapis pertama sinkronisasi): frame dan jam tiruan, tanpa kamera."""

import json

import numpy as np
import pytest

from communication import topics
from communication.contracts import UiCommand
from layanan._umum import PenerbitMemori
from layanan.inferensi import LayananInferensi, SetelanInferensi, SumberWajahSimulasi
from layanan.log_sesi import LogSesi, jarak_antar_frame

FS = 30.0
KUNCI_BOLEH = {
    "session_id", "peristiwa", "t_monotonik_s", "t_sistem_epoch_s", "t_sistem_lokal",
    "command", "t_frame_s", "durasi_s", "n_frame", "hr_bpm", "quality_passed", "simulated",
    "jarak_frame_median_ms", "jarak_frame_p95_ms",
}


class Jam:
    """Clock monotonik tiruan yang maju 1/FS tiap panggilan; jam sistem bisa diloncatkan."""

    def __init__(self):
        self.mono, self.geser_sistem = 1000.0, 0.0

    def jam_mono(self):
        self.mono += 1 / FS
        return self.mono

    def jam_sistem(self):
        return 1_798_000_000.0 + self.mono + self.geser_sistem


def _perintah(p, command, sid="S1"):
    p.terbit(topics.TOPIC_UI_COMMAND, UiCommand(session_id=sid, command=command).to_json(), 1)


def _baca(folder, sid="S1"):
    return [json.loads(b) for b in (folder / f"{sid}.jsonl").read_text("utf-8").splitlines()]


def _layanan(tmp_path, jam):
    p = PenerbitMemori("s")
    ls = LogSesi(tmp_path, jam_mono=jam.jam_mono, jam_sistem=jam.jam_sistem)
    lay = LayananInferensi(
        p, lambda x: np.tile([[0.4, -0.3]], (len(x), 1)), SetelanInferensi(durasi_s=20),
        log_sesi=ls,
    )
    return p, lay


def test_sesi_selesai_mencatat_hr_dan_jarak_frame(tmp_path):
    jam = Jam()
    p, lay = _layanan(tmp_path, jam)
    _perintah(p, "start_session")
    src = SumberWajahSimulasi()
    t, hasil = 0.0, None
    while hasil is None:
        t += 1 / FS if int(t * FS) != 300 else 0.1  # satu frame terlambat sekitar 100 ms
        lm, rgb = src.frame(t)
        hasil = lay.langkah(t, lm, rgb)
    baris = _baca(tmp_path)
    assert [b["peristiwa"] for b in baris] == ["perintah", "fase_ukur_mulai", "fase_ukur_selesai"]
    akhir = baris[-1]
    assert akhir["hr_bpm"] == hasil.heart_rate_bpm and akhir["quality_passed"] is True
    assert akhir["jarak_frame_median_ms"] == pytest.approx(1000 / FS, abs=0.01)
    assert akhir["n_frame"] > 590 and akhir["durasi_s"] >= 20
    for b in baris:
        assert set(b) <= KUNCI_BOLEH, "log hanya boleh berisi angka agregat, tanpa landmark"


def test_jam_sistem_berubah_di_tengah_sesi(tmp_path):
    jam = Jam()
    p, lay = _layanan(tmp_path, jam)
    _perintah(p, "start_session")
    src = SumberWajahSimulasi()
    for i in range(1, int(20 * FS) + 2):
        if i == 200:
            jam.geser_sistem = -3600.0  # mis. NTP atau zona waktu diubah saat sesi berjalan
        if lay.langkah(i / FS, *src.frame(i / FS)) is not None:
            break
    baris = _baca(tmp_path)
    mono = [b["t_monotonik_s"] for b in baris]
    assert mono == sorted(mono), "clock monotonik tetap naik walau jam sistem mundur"
    selisih = [b["t_sistem_epoch_s"] - b["t_monotonik_s"] for b in baris]
    assert selisih[-1] - selisih[0] == pytest.approx(-3600.0, abs=1e-3)


def test_sesi_dibatalkan_tanpa_hasil(tmp_path):
    jam = Jam()
    p, lay = _layanan(tmp_path, jam)
    _perintah(p, "start_session")
    src = SumberWajahSimulasi()
    for i in range(1, 91):
        assert lay.langkah(i / FS, *src.frame(i / FS)) is None
    _perintah(p, "end_session")
    peristiwa = [(b["peristiwa"], b.get("command"), b.get("n_frame")) for b in _baca(tmp_path)]
    assert peristiwa == [
        ("perintah", "start_session", None),
        ("fase_ukur_mulai", None, None),
        ("perintah", "end_session", None),
        ("fase_ukur_batal", None, 90),
    ]
    assert not p.dari(topics.TOPIC_INFERENCE_RESULT)


def test_start_session_baru_membatalkan_sesi_aktif(tmp_path):
    jam = Jam()
    p, lay = _layanan(tmp_path, jam)
    _perintah(p, "start_session", sid="S1")
    src = SumberWajahSimulasi()
    for i in range(1, 31):
        lay.langkah(i / FS, *src.frame(i / FS))
    _perintah(p, "start_session", sid="S2")
    assert [b["peristiwa"] for b in _baca(tmp_path, "S1")][-1] == "fase_ukur_batal"
    assert lay.sesi.session_id == "S2"


def test_session_id_tidak_keluar_dari_folder_log(tmp_path):
    LogSesi(tmp_path / "log").catat("../../luar", "perintah", command="wake")
    assert [f.name for f in (tmp_path / "log").iterdir()] == ["______luar.jsonl"]
    assert not (tmp_path / "luar.jsonl").exists()


def test_gagal_tulis_tidak_menghentikan_layanan(tmp_path):
    berkas = tmp_path / "bukan_folder"
    berkas.write_text("x")
    baris = LogSesi(berkas).catat("S1", "perintah", command="start_session")
    assert baris["peristiwa"] == "perintah"


def test_jarak_antar_frame_kosong_dan_satu_frame():
    assert jarak_antar_frame([]) == {"jarak_frame_median_ms": None, "jarak_frame_p95_ms": None}
    assert jarak_antar_frame([0.0])["jarak_frame_p95_ms"] is None
