"""Layanan gestur, suara, dan cuaca dalam mode simulasi dengan penerbit memori (tanpa broker)."""

import json
import time

import pytest

from communication import topics
from communication.contracts import (
    GestureEvent,
    UiCommand,
    VoiceEvent,
    VoiceRequest,
    WeatherCurrent,
)
from interaction import tangan_sintetis as ts
from layanan import cuaca as C
from layanan import gestur as G
from layanan import suara as S
from layanan._umum import PenerbitMemori, mode_dari_env

SID = "2026-12-01T10-00-00_abcd"


# ---------------------------------------------------------------- kontrak 2.1.0
def test_kontrak_suara_dan_cuaca_menolak_isian_salah():
    with pytest.raises(ValueError, match="action"):
        VoiceRequest(session_id=SID, action="rekam").validate()
    with pytest.raises(ValueError, match="text"):
        VoiceRequest(session_id=SID, action="say", text="  ").validate()
    with pytest.raises(ValueError, match="intent"):
        VoiceEvent(
            session_id=SID, intent="pesan_kopi", score=1.0, source="simulasi"
        ).validate()
    with pytest.raises(ValueError, match="humidity"):
        WeatherCurrent(
            session_id=SID,
            temperature_c=30.0,
            humidity_pct=120.0,
            weather_code=1000,
            condition="Cerah",
            observed_at=0,
            source="simulasi",
        ).validate()
    d = json.loads(VoiceRequest(session_id=SID, action="listen").to_json())
    assert d["schema_version"] == "2.1.0" and d["listen_s"] == 4.0


# ---------------------------------------------------------------- gestur
def test_urai_kamera_dan_pipa_csi():
    assert G.urai_kamera("sim").jenis == "sim"
    assert G.urai_kamera("csi:1") == G.SpesKamera("csi", 1)
    assert G.urai_kamera("webcam:0") == G.SpesKamera("webcam", 0)
    for salah in ("csi", "usb:0", "webcam:x"):
        with pytest.raises(SystemExit):
            G.urai_kamera(salah)
    pipa = G.pipa_csi(1, 1280, 720, 30)
    assert (
        "sensor-id=1" in pipa
        and "width=1280" in pipa
        and pipa.endswith("max-buffers=1")
    )


def test_gestur_menerbitkan_kursor_pilih_dan_diam_saat_fase_ukur():
    p = PenerbitMemori(SID)
    lay = G.LayananGestur(p)
    t = 0.0
    for _ in range(10):
        lay.langkah(ts.tunjuk(), 0.95, t)
        t += 1 / 30
    for _ in range(5):
        lay.langkah(ts.cubit(0.1), 0.95, t)
        t += 1 / 30
    jenis = [
        GestureEvent.from_json(json.dumps(d)).gesture
        for d in p.dari(topics.TOPIC_GESTURE_EVENT)
    ]
    assert "pointer" in jenis and jenis.count("select") == 1
    seq = [d["seq"] for d in p.dari(topics.TOPIC_GESTURE_EVENT)]
    assert seq == list(range(len(seq)))
    # UI memulai sesi: tidak ada peristiwa lagi sampai hasil ditampilkan.
    p.terbit(
        topics.TOPIC_UI_COMMAND,
        UiCommand(session_id=SID, command="start_session").to_json(),
        1,
    )
    n = len(p.dari(topics.TOPIC_GESTURE_EVENT))
    for _ in range(20):
        lay.langkah(ts.tunjuk(), 0.95, t)
        t += 1 / 30
    assert len(p.dari(topics.TOPIC_GESTURE_EVENT)) == n
    p.terbit(
        topics.TOPIC_UI_COMMAND,
        UiCommand(session_id=SID, command="show_result").to_json(),
        1,
    )
    for _ in range(5):
        lay.langkah(ts.tunjuk(), 0.95, t)
        t += 1 / 30
    assert len(p.dari(topics.TOPIC_GESTURE_EVENT)) > n
    # Perintah rusak diabaikan, tidak menghentikan layanan.
    p.terbit(topics.TOPIC_UI_COMMAND, json.dumps({"command": "x"}), 1)


def test_tangan_simulasi_memicu_semua_jenis_peristiwa():
    p = PenerbitMemori(SID)
    lay = G.LayananGestur(p)
    sim = G.TanganSimulasi()
    for k in range(int(G.TanganSimulasi.PERIODE * 30) + 1):
        t = sim.t0 + k / 30
        lm, skor = sim.titik(t)
        lay.langkah(lm, skor, t)
    jenis = {d["gesture"] for d in p.dari(topics.TOPIC_GESTURE_EVENT)}
    assert jenis == {"pointer", "select", "back", "hand_lost"}
    for d in p.dari(topics.TOPIC_GESTURE_EVENT):
        assert set(d) == {
            "schema_version",
            "session_id",
            "seq",
            "gesture",
            "x",
            "y",
            "score",
            "ts",
        }


# ---------------------------------------------------------------- suara
@pytest.mark.parametrize(
    "teks, niat",
    [
        ("Mulai sesi sekarang", "mulai_sesi"),
        ("tolong lihat hasil", "lihat_hasil"),
        ("bagaimana cuaca hari ini?", "cuaca"),
        ("ayo latihan napas", "latihan_napas"),
        ("kembali", "kembali"),
        ("apa kabar", "tidak_dikenal"),
        ("hasilnya", "tidak_dikenal"),  # kata utuh saja, bukan potongan kata
    ],
)
def test_cocokkan_niat(teks, niat):
    assert S.cocokkan_niat(teks)[0] == niat


def test_suara_simulasi_hanya_menerbitkan_niat():
    p = PenerbitMemori(SID)
    lay = S.buat_layanan(p, "simulasi")
    for _ in range(len(S.SKRIP_SIMULASI)):
        lay.dengar(1.0)
    ev = p.dari(topics.TOPIC_VOICE_EVENT)
    assert [e["intent"] for e in ev] == [
        "mulai_sesi",
        "lihat_hasil",
        "cuaca",
        "latihan_napas",
        "kembali",
        "tidak_dikenal",
    ]
    for e in ev:
        assert "text" not in e and "audio" not in e and e["source"] == "simulasi"


def test_suara_lewat_permintaan_ui():
    p = PenerbitMemori(SID)
    lay = S.buat_layanan(p, "simulasi")
    p.terbit(
        topics.TOPIC_VOICE_REQUEST,
        VoiceRequest(session_id=SID, action="say", text="Halo").to_json(),
        1,
    )
    p.terbit(
        topics.TOPIC_VOICE_REQUEST, json.dumps({"action": "listen"}), 1
    )  # tanpa field wajib
    batas = time.monotonic() + 2.0
    while not lay.penyuara.diucapkan and time.monotonic() < batas:
        time.sleep(0.01)
    assert lay.penyuara.diucapkan == [4]
    assert p.dari(topics.TOPIC_VOICE_EVENT) == []


def test_mode_google_tanpa_kredensial_berhenti_dengan_pesan(monkeypatch):
    monkeypatch.delenv(S.ENV_KREDENSIAL, raising=False)
    with pytest.raises(SystemExit, match=S.ENV_KREDENSIAL):
        S._cek_kredensial()


def test_mode_dari_env(monkeypatch):
    monkeypatch.setenv("MOODIN_X", "Simulasi")
    assert mode_dari_env("MOODIN_X", ("mati", "simulasi"), "mati", None) == "simulasi"
    assert mode_dari_env("MOODIN_X", ("mati", "simulasi"), "mati", "mati") == "mati"
    monkeypatch.setenv("MOODIN_X", "nyala")
    with pytest.raises(SystemExit, match="tidak dikenal"):
        mode_dari_env("MOODIN_X", ("mati", "simulasi"), "mati", None)


# ---------------------------------------------------------------- cuaca
RESPONS = {
    "data": {
        "time": "2026-12-01T03:00:00Z",
        "values": {"temperature": 30.46, "humidity": 71, "weatherCode": 1101},
    },
    "location": {"lat": -7.28, "lon": 112.79},
}


def test_urai_respons_tomorrow():
    d = C.urai_respons(RESPONS)
    assert d["temperature_c"] == 30.5 and d["condition"] == "Berawan sebagian"
    assert d["observed_at"] == 1796094000000
    with pytest.raises(ValueError, match="data.values"):
        C.urai_respons({"data": {}})


class _KlienPalsu:
    def __init__(self):
        self.n = 0
        self.gagal = False

    def ambil(self):
        self.n += 1
        if self.gagal:
            raise RuntimeError(
                "tomorrow.io menjawab HTTP 429; periksa kunci dan kuota."
            )
        return C.urai_respons(RESPONS)


def test_cuaca_cache_dan_tanda_basi(tmp_path):
    p = PenerbitMemori(SID)
    k = _KlienPalsu()
    berkas = tmp_path / "cuaca.json"
    lay = C.LayananCuaca(p, k, C.Cache(str(berkas)), interval_s=900)
    lay.siklus()
    lay.siklus()
    assert k.n == 1  # siklus kedua memakai cache
    assert "apikey" not in berkas.read_text(encoding="utf-8")
    lay.cache.diambil_ms -= 901_000
    k.gagal = True
    ev = lay.siklus()
    assert ev.stale and ev.temperature_c == 30.5
    pesan = p.pesan[-1]
    assert (
        pesan[0] == topics.TOPIC_WEATHER_CURRENT and pesan[2] == 1 and pesan[3] is True
    )
    # UI yang baru berlangganan langsung mendapat pesan retained.
    dapat = []
    p.langgan(topics.TOPIC_WEATHER_CURRENT, 1, dapat.append)
    assert json.loads(dapat[0])["stale"] is True
    # Cache dari berkas dipakai setelah layanan mulai ulang.
    assert C.Cache(str(berkas)).isi["condition"] == "Berawan sebagian"


def test_cuaca_tanpa_data_tidak_menerbitkan():
    p = PenerbitMemori(SID)
    k = _KlienPalsu()
    k.gagal = True
    assert C.LayananCuaca(p, k, C.Cache(), 900).siklus() is None and p.pesan == []


def test_kunci_disamarkan_dan_wajib():
    assert (
        C.samarkan("gagal ke ...apikey=RAHASIA123", "RAHASIA123")
        == "gagal ke ...apikey=***"
    )
    with pytest.raises(SystemExit, match=C.ENV_KUNCI):
        C.KlienTomorrow("", 0.0, 0.0)
    with pytest.raises(SystemExit):
        C.urai_lokasi("100,200")
    assert C.urai_lokasi("-7.28,112.79") == (-7.28, 112.79)


def test_cuaca_mode_otomatis_dan_cache_sumber_lain_diabaikan(tmp_path):
    assert C.pilih_mode("otomatis", "kunci") == "tomorrow"
    assert C.pilih_mode("otomatis", "") == "simulasi" and C.pilih_mode("otomatis", None) == "simulasi"
    assert C.pilih_mode("mati", "kunci") == "mati"
    berkas = tmp_path / "cuaca.json"
    C.Cache(str(berkas)).simpan(C.KlienSimulasi().ambil())
    # Cache simulasi tidak boleh terbit sebagai data nyata setelah pindah ke tomorrow.
    assert C.Cache(str(berkas), C.SUMBER_NYATA).isi is None
    assert C.Cache(str(berkas), topics.SOURCE_SIMULATION).isi["source"] == "simulasi"


def test_hapus_retained_cuaca_lama():
    p = PenerbitMemori(SID)
    C.LayananCuaca(p, C.KlienSimulasi(), C.Cache(), 900).siklus()
    assert topics.TOPIC_WEATHER_CURRENT in p.retained
    p.hapus_retained(topics.TOPIC_WEATHER_CURRENT)
    dapat = []
    p.langgan(topics.TOPIC_WEATHER_CURRENT, 1, dapat.append)
    assert dapat == []


def test_dialog_sapaan_mulai_dan_bacakan_hasil():
    import time as _t

    from communication.contracts import UiCommand
    from layanan import suara as Su

    p = PenerbitMemori(SID)
    lay = Su.buat_layanan(p, "simulasi")
    d = Su.Dialog(p, lay)
    p.terbit(topics.TOPIC_UI_COMMAND, UiCommand(session_id="ui", command="wake").to_json(), 1)
    p.terbit(topics.TOPIC_UI_COMMAND, UiCommand(session_id="ui", command="start_session").to_json(), 1)
    hasil = {"mood_label": "Rileks", "stress_label": "Normal", "heart_rate_bpm": 71.6, "simulated": True}
    p.terbit(topics.TOPIC_INFERENCE_RESULT, json.dumps(hasil), 1)
    _t.sleep(0.2)
    assert d.diucapkan[0] == Su.KALIMAT_SAPAAN and d.diucapkan[1] == Su.KALIMAT_MULAI
    assert d.diucapkan[2].startswith("Ini hasil simulasi.") and "rileks" in d.diucapkan[2]
    assert "72 per menit" in d.diucapkan[2] and "bukan diagnosis" in d.diucapkan[2]
    assert "Data belum cukup" in Su.kalimat_hasil({"quality_passed": False, "mood_label": "Netral"})
