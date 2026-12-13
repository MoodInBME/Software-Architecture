"""Konversi SCP-ECG Holter dengan berkas sintetis (byte buatan, tanpa data peserta)."""

import json

import numpy as np
import pytest

from scripts.ecg import scp_ke_csv as S


def _ecg_lsb(fs, n, t_r, amp=900):
    """Sinyal 12 bit: baseline 2048 dengan puncak R Gaussian sempit di waktu t_r (detik)."""
    t = np.arange(n) / fs
    x = np.full(n, 2048.0) + 30 * np.sin(2 * np.pi * 0.3 * t)
    for tr in t_r:
        x += amp * np.exp(-0.5 * ((t - tr) / 0.012) ** 2)
        x -= 150 * np.exp(-0.5 * ((t - tr - 0.04) / 0.015) ** 2)
    return np.clip(np.round(x), 0, 4095).astype(np.int32)


def _scp(fs=150.0, nilai=None, interval_nol=False, ekor=0, n=S.N_MAKS):
    b = bytearray(S.AKHIR_DATA + ekor)
    b[10:16] = S.TANDA
    iv = 0 if interval_nol else int(round(1e6 / fs))
    b[S.POS_INTERVAL], b[S.POS_INTERVAL + 1] = iv & 0xFF, iv >> 8
    if nilai is None:
        nilai = np.full(n, 2048)
    for i, v in enumerate(nilai[:n]):
        b[S.AWAL_DATA + 2 * i] = int(v) & 0xFF
        b[S.AWAL_DATA + 2 * i + 1] = (int(v) >> 8) & 0x0F | 0xA0  # nibble atas harus diabaikan
    return bytes(b[: S.AWAL_DATA + 2 * n] if n < S.N_MAKS else b)


def test_fs_jumlah_sampel_dan_skala():
    r = S.baca_scp(_scp(fs=250.0, nilai=np.r_[2048 + 1024, np.full(S.N_MAKS - 1, 2048)]))
    assert r.fs == pytest.approx(250.0) and r.n == 4500 and r.durasi_s == pytest.approx(18.0)
    assert r.ecg_mv[0] == pytest.approx(5.0) and r.ecg_mv[1] == 0.0
    assert r.peringatan == []


def test_peringatan_fs_cadangan_dan_data_terpotong():
    r = S.baca_scp(_scp(interval_nol=True, ekor=600))
    assert r.fs == 150.0
    teks = " ".join(r.peringatan)
    assert "150 Hz" in teks and "tidak terbaca" in teks
    pendek = S.baca_scp(_scp(n=1000))
    assert pendek.n == 1000 and "kurang dari 4500" in pendek.peringatan[0]


def test_bukan_scp_ditolak_dan_fs_berbeda_tidak_disambung():
    with pytest.raises(ValueError, match="SCPECG"):
        S.baca_scp(bytes(9300))
    a, b = S.baca_scp(_scp(fs=150.0)), S.baca_scp(_scp(fs=250.0))
    with pytest.raises(ValueError, match="fs antarberkas berbeda"):
        S.gabung([a, b])


def test_puncak_r_parabolik_lebih_tepat_dan_ibi():
    fs = 150.0
    rng = np.random.default_rng(0)
    ibi_benar = 800 + rng.normal(0, 25, 36)
    t_r = 0.5 + np.cumsum(np.r_[0, ibi_benar]) / 1000.0
    t_r = t_r[t_r < 29.5]
    nilai = _ecg_lsb(fs, S.N_MAKS, t_r)
    r = S.baca_scp(_scp(fs=fs, nilai=nilai))
    t_det = S.puncak_r(r.ecg_mv, fs)
    assert t_det.size == t_r.size
    galat = np.abs(t_det - t_r)
    galat_bulat = np.abs(np.round(t_r * fs) / fs - t_r)
    assert galat.max() < 0.004 and galat.mean() < galat_bulat.mean() + 0.001
    ibi = S.ibi_dari_r(t_det)
    assert np.abs(ibi["ibi_ms"] - np.diff(t_r) * 1000).max() < 8.0
    assert ibi["valid"].all()


def test_polaritas_terbalik_tetap_terdeteksi():
    fs = 150.0
    t_r = np.arange(0.5, 29.5, 0.75)
    nilai = 4096 - _ecg_lsb(fs, S.N_MAKS, t_r)
    r = S.baca_scp(_scp(fs=fs, nilai=nilai))
    assert S.puncak_r(r.ecg_mv, fs).size == t_r.size


def test_cli_menulis_csv_tanpa_identitas_dan_menolak_folder_repo(tmp_path, capsys):
    fs = 150.0
    t_r = np.arange(0.5, 29.5, 0.8)
    p1, p2 = tmp_path / "ECG2.SCP", tmp_path / "ECG10.SCP"
    p1.write_bytes(_scp(fs=fs, nilai=_ecg_lsb(fs, S.N_MAKS, t_r)))
    p2.write_bytes(_scp(fs=fs, nilai=_ecg_lsb(fs, S.N_MAKS, t_r)))
    assert [p.name for p in S.urutkan_berkas([p2, p1])] == ["ECG2.SCP", "ECG10.SCP"]
    out = tmp_path / "keluar"
    kode = S.main([str(p2), str(p1), "--kode", "P01", "--keluaran", str(out), "--mulai", "2027-04-26T13:05:12"])
    assert kode == 0
    kepala = (out / "ecg_P01.csv").read_text(encoding="utf-8").splitlines()[0]
    assert kepala == "kode_subjek,sample_index,time_s,timestamp,ecg_mv"
    assert "2027-04-26T13:05:12.000" in (out / "ecg_P01.csv").read_text(encoding="utf-8")
    ring = json.loads((out / "ringkasan_P01.json").read_text(encoding="utf-8"))
    assert ring["n_sampel"] == 9000 and ring["durasi_s"] == pytest.approx(60.0, abs=0.01)
    assert ring["hr_mean_bpm"] == pytest.approx(75.0, abs=1.0)
    with pytest.raises(SystemExit):
        S.main([str(p1), "--kode", "P01", "--keluaran", str(S.AKAR_REPO / "keluar_ecg")])
    with pytest.raises(SystemExit):
        S.main([str(p1), "--kode", "Budi Santoso", "--keluaran", str(out)])
