"""Fitur HRV pada sinyal pulsa sintetis dengan IBI yang diketahui."""

import numpy as np
import pytest

from models.stress import hrv as H

FS = 64.0


def pulsa(
    ibi_ms: np.ndarray, fs: float = FS, derau: float = 0.0, seed: int = 0
) -> np.ndarray:
    """Gelombang pulsa: satu puncak Gauss sempit per detak pada waktu kumulatif IBI."""
    t_puncak = np.cumsum(np.r_[0.5, ibi_ms / 1000.0])
    n = int((t_puncak[-1] + 0.5) * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    for tp in t_puncak:
        x += np.exp(-0.5 * ((t - tp) / 0.1) ** 2)
    rng = np.random.default_rng(seed)
    return x + derau * rng.standard_normal(n)


def ibi_bermodulasi(durasi_s, mean_ms=800.0, a_lf=0.0, a_hf=0.0, f_lf=0.1, f_hf=0.25):
    out, t = [], 0.0
    while t < durasi_s:
        v = (
            mean_ms
            + a_lf * np.sin(2 * np.pi * f_lf * t)
            + a_hf * np.sin(2 * np.pi * f_hf * t)
        )
        out.append(v)
        t += v / 1000.0
    return np.array(out)


def test_fitur_waktu_ibi_tetap():
    x = pulsa(np.full(80, 750.0))
    f = H.fitur_jendela(x, FS, H.SetelanHRV())
    assert abs(f["mean_nn"] - 750.0) < 10
    assert abs(f["mean_hr"] - 80.0) < 1.5
    assert f["rmssd"] < 20 and f["sdnn"] < 20


def test_rmssd_dan_sdnn_naik_dengan_variabilitas():
    tenang = H.fitur_jendela(pulsa(ibi_bermodulasi(60, a_hf=10)), FS, H.SetelanHRV())
    variatif = H.fitur_jendela(pulsa(ibi_bermodulasi(60, a_hf=60)), FS, H.SetelanHRV())
    assert variatif["rmssd"] > 2 * tenang["rmssd"]
    assert variatif["sdnn"] > 2 * tenang["sdnn"]


def test_saring_ibi_membuang_puncak_salah():
    ibi = np.full(30, 800.0)
    ibi[10] = 400.0  # puncak ganda
    ibi[20] = 1600.0  # puncak terlewat
    ibi[25] = 2500.0  # di luar rentang fisiologis
    t = np.cumsum(ibi) / 1000.0
    _, ibi2 = H.saring_ibi(t, ibi, H.SetelanHRV())
    assert ibi2.size == 27 and np.all(ibi2 == 800.0)


@pytest.mark.parametrize("metode", ["welch", "lombscargle"])
def test_lf_hf_mengikuti_modulasi(metode):
    s = H.SetelanHRV(metode_frekuensi=metode, fitur=H.FITUR_WAKTU + H.FITUR_FREKUENSI)
    dominan_lf = H.fitur_jendela(pulsa(ibi_bermodulasi(130, a_lf=50, a_hf=10)), FS, s)
    dominan_hf = H.fitur_jendela(pulsa(ibi_bermodulasi(130, a_lf=10, a_hf=50)), FS, s)
    assert dominan_lf["lf_hf"] > 3.0
    assert dominan_hf["lf_hf"] < 1 / 3.0


def test_frekuensi_ditolak_pada_jendela_pendek():
    s = H.SetelanHRV(fitur=H.FITUR_WAKTU + H.FITUR_FREKUENSI)
    with pytest.raises(ValueError, match="minimal 120"):
        H.fitur_jendela(pulsa(np.full(70, 800.0)), FS, s)
    s60 = H.SetelanHRV(min_lf_s=60.0, fitur=H.FITUR_WAKTU + H.FITUR_FREKUENSI)
    assert "lf_hf" in H.fitur_jendela(pulsa(ibi_bermodulasi(62, a_lf=40)), FS, s60)


def test_sinyal_datar_memberi_none():
    datar = np.linspace(0, 1e-9, int(60 * FS))
    assert H.fitur_jendela(datar, FS, H.SetelanHRV()) is None


def test_setelan_menolak_isian_salah():
    with pytest.raises(ValueError):
        H.SetelanHRV(metode_frekuensi="fft")
    with pytest.raises(ValueError):
        H.SetelanHRV(fitur=("pnn50",))


def test_alasan_penolakan():
    s = H.SetelanHRV()
    assert H.analisis_jendela(np.zeros(int(60 * FS)), FS, s).alasan == "sinyal_datar"
    # Denyut hanya di 10 detik pertama: puncak jauh di bawah jumlah minimum untuk 60 s.
    x = np.zeros(int(60 * FS))
    x[: int(10 * FS)] = pulsa(np.full(12, 800.0))[: int(10 * FS)]
    assert H.analisis_jendela(x, FS, s).alasan == "denyut_kurang"
    # Sepertiga IBI dibuat menyimpang 35 persen: ditolak oleh median lokal, bukan rentang.
    ibi = np.full(75, 800.0)
    ibi[::3] = 1080.0
    h = H.analisis_jendela(pulsa(ibi), FS, s)
    assert h.alasan == "artefak_median_lokal" and h.n_artefak > 0 and h.n_luar_rentang == 0
    ok = H.analisis_jendela(pulsa(np.full(75, 800.0)), FS, s)
    assert ok.valid and ok.alasan is None
    assert set(H.ALASAN) >= {"denyut_kurang", "ibi_di_luar_rentang", "artefak_median_lokal"}


def test_interpolasi_256hz_mengurangi_galat_kuantisasi():
    ibi = ibi_bermodulasi(62, a_hf=15)
    acuan = H.fitur_waktu(ibi[1:-1])["rmssd"]
    x = pulsa(ibi)
    tanpa = H.fitur_jendela(x, FS, H.SetelanHRV(fs_puncak=None))
    dengan = H.fitur_jendela(x, FS, H.SetelanHRV(fs_puncak=256.0))
    assert abs(dengan["rmssd"] - acuan) < abs(tanpa["rmssd"] - acuan)


def _pulsa_dikrotik(ibi_ms: np.ndarray, fs: float = FS, tinggi: float = 0.7) -> np.ndarray:
    """Pulsa dengan gelombang kedua setinggi ``tinggi`` pada 0,4 periode sesudah puncak sistolik."""
    t_puncak = np.cumsum(np.r_[0.5, ibi_ms / 1000.0])
    n = int((t_puncak[-1] + 0.5) * fs)
    t = np.arange(n) / fs
    x = np.zeros(n)
    for tp, ibi in zip(t_puncak, np.r_[ibi_ms, ibi_ms[-1]] / 1000.0):
        x += np.exp(-0.5 * ((t - tp) / 0.06) ** 2)
        x += tinggi * np.exp(-0.5 * ((t - tp - 0.4 * ibi) / 0.06) ** 2)
    return x


def test_jarak_relatif_hr_menolak_gelombang_dikrotik():
    x = _pulsa_dikrotik(np.full(80, 1000.0))
    mati = H.analisis_jendela(x, FS, H.SetelanHRV())
    nyala = H.analisis_jendela(x, FS, H.SetelanHRV(jarak_relatif_hr=0.6))
    # Tanpa opsi, gelombang kedua ikut terhitung sehingga jumlah puncak hampir dua kali lipat.
    assert mati.n_puncak > 1.5 * nyala.n_puncak
    assert nyala.valid and abs(nyala.fitur["mean_hr"] - 60.0) < 1.5


def test_jarak_relatif_hr_tidak_mengubah_pulsa_bersih():
    x = pulsa(ibi_bermodulasi(60, a_hf=40))
    a = H.fitur_jendela(x, FS, H.SetelanHRV())
    b = H.fitur_jendela(x, FS, H.SetelanHRV(jarak_relatif_hr=0.6))
    assert a is not None and b is not None
    assert abs(a["mean_nn"] - b["mean_nn"]) < 1.0 and abs(a["rmssd"] - b["rmssd"]) < 1.0


def test_jarak_relatif_hr_rentang_dan_config():
    with pytest.raises(ValueError, match="jarak_relatif_hr"):
        H.SetelanHRV(jarak_relatif_hr=1.2)
    assert H.setelan_untuk(60.0).jarak_relatif_hr is None
    assert H.setelan_untuk(60.0, jarak_relatif_hr=0.6).jarak_relatif_hr == 0.6
    assert abs(H.frekuensi_dominan(pulsa(np.full(70, 800.0)), FS) - 1.25) < 0.07


def test_frekuensi_dominan_memilih_fundamental_saat_harmonik_lebih_kuat():
    x = H.filter_pulsa(_pulsa_dikrotik(np.full(80, 1000.0)), FS)
    assert abs(H.frekuensi_dominan(x, FS) - 1.0) < 0.07
    # HR 120 bpm tanpa gelombang kedua: setengahnya (1 Hz) tidak berdaya, tetap 2 Hz.
    assert abs(H.frekuensi_dominan(H.filter_pulsa(pulsa(np.full(140, 500.0)), FS), FS) - 2.0) < 0.07


def _sinus(komponen, fs=64.0, durasi=60.0):
    t = np.arange(0.0, durasi, 1.0 / fs)
    return sum(a * np.sin(2 * np.pi * f * t) for f, a in komponen)


def test_cek_harmonik_menolak_subharmonik_tanpa_harmonik_ketiga():
    # Puncak di 1,75 Hz dan energi di 0,875 Hz, tanpa komponen 2,625 Hz: HR asli 105 bpm.
    y = H.filter_pulsa(_sinus([(1.75, 1.0), (0.875, 0.6)]), 64.0)
    assert abs(H.frekuensi_dominan(y, 64.0) - 0.875) < 0.07
    assert abs(H.frekuensi_dominan(y, 64.0, cek_harmonik=True) - 1.75) < 0.07


def test_cek_harmonik_menerima_deret_harmonik_lengkap():
    # Fundamental 0,9 Hz dengan harmonik kedua dominan dan harmonik ketiga ada.
    y = H.filter_pulsa(_sinus([(0.9, 0.6), (1.8, 1.0), (2.7, 0.3)]), 64.0)
    assert abs(H.frekuensi_dominan(y, 64.0, cek_harmonik=True) - 0.9) < 0.07


def test_cek_harmonik_bawaan_mati():
    assert H.SetelanHRV().cek_harmonik is False
    assert H.setelan_untuk(60.0).cek_harmonik is False
    assert H.setelan_untuk(60.0, jarak_relatif_hr=0.6, cek_harmonik=True).cek_harmonik is True


def test_sembilan_fitur_dan_frekuensi_saja():
    assert len(H.PRESET_FITUR["sembilan"]) == 9
    assert H.PRESET_FITUR["frekuensi_saja"] == ("lf", "hf", "lf_hf")
    cfg = H.baca_config()
    assert cfg["hrv"]["fitur_hrv"] == "sembilan" and cfg["hrv"]["jendela_utama_s"] == 120
    s120 = H.setelan_untuk(120, cfg)
    assert s120.fitur == H.PRESET_FITUR["sembilan"]
    assert H.setelan_untuk(60, cfg).fitur == H.FITUR_WAKTU
    cfg["hrv"]["fitur_hrv"] = "frekuensi_saja"
    assert H.setelan_untuk(120, cfg).fitur == H.FITUR_FREKUENSI
    cfg["hrv"]["fitur_hrv"] = "tiga"
    with pytest.raises(ValueError):
        H.setelan_untuk(120, cfg)
    f = H.fitur_jendela(pulsa(ibi_bermodulasi(125, a_lf=40, a_hf=20)), FS, s120)
    assert set(H.PRESET_FITUR["sembilan"]) <= set(f)


def test_std_hr_dan_sd2_poincare():
    ibi = np.array([800.0, 820.0, 790.0, 810.0, 805.0, 795.0])
    f = H.fitur_waktu(ibi)
    sdnn, sdsd = ibi.std(ddof=1), np.diff(ibi).std(ddof=1)
    assert f["sd2"] == pytest.approx(np.sqrt(2 * sdnn**2 - 0.5 * sdsd**2))
    assert f["std_hr"] == pytest.approx((60000.0 / ibi).std(ddof=1))
    tetap = H.fitur_waktu(np.full(10, 750.0))
    assert tetap["sd2"] == 0.0 and tetap["std_hr"] == 0.0
