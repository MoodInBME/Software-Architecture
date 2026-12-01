"""Cap waktu UBFC-rPPG: duplikat digabung, waktu turun ditolak, kisi seragam mengikuti waktu asli."""

import numpy as np
import pytest

from data.loaders import ubfc_rppg as R


def _tulis(path, ppg, hr, t):
    path.write_text("\n".join(" ".join(f"{v:.9e}" for v in a) for a in (ppg, hr, t)))


def test_normal_tanpa_duplikat():
    t = np.arange(0, 60, 1 / 30)
    a = R.AcuanUBFCrPPG(np.sin(t), np.full_like(t, 70.0), t)
    assert a.n_duplikat == 0 and a.gabung_duplikat() is a
    assert abs(a.fs - 30.0) < 1e-9
    x, fs = a.seragam()
    assert abs(fs - 30.0) < 1e-6 and x.size == t.size
    assert np.allclose(x, np.sin(t), atol=1e-9)


def test_duplikat_digabung_dengan_rerata(tmp_path):
    t = np.array([0.0, 0.033, 0.033, 0.066, 0.1, 0.1, 0.1, 0.133])
    ppg = np.array([1.0, 2.0, 4.0, 5.0, 6.0, 9.0, 12.0, 7.0])
    hr = np.arange(t.size, dtype=float)
    p = tmp_path / "ground_truth.txt"
    _tulis(p, ppg, hr, t)
    a = R.baca_ground_truth(p)
    assert a.n_duplikat == 3
    g = a.gabung_duplikat()
    assert np.allclose(g.t, [0.0, 0.033, 0.066, 0.1, 0.133])
    assert np.allclose(g.ppg, [1.0, 3.0, 5.0, 9.0, 7.0])
    assert np.allclose(g.hr_oksimeter, [0.0, 1.5, 3.0, 5.0, 7.0])
    assert abs(a.fs - 4 / 0.133) < 1e-9  # dari cap waktu unik, tidak gagal


def test_waktu_turun_ditolak(tmp_path):
    t = np.array([0.0, 0.033, 0.066, 0.05, 0.1])
    with pytest.raises(ValueError, match="turun di indeks 3"):
        R.AcuanUBFCrPPG(np.zeros(5), np.zeros(5), t)
    p = tmp_path / "ground_truth.txt"
    _tulis(p, np.zeros(5), np.zeros(5), t)
    with pytest.raises(ValueError, match="ground_truth.txt"):
        R.baca_ground_truth(p)


def test_seragam_memakai_waktu_asli_saat_ada_celah():
    # Sinus 1.2 Hz dicuplik tidak seragam dengan celah 0.8 s dan satu cap waktu ganda.
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.choice([0.033, 0.041], size=1800))
    t = np.r_[0.0, t]
    t[900:] += 0.8
    t = np.insert(t, 400, t[400])
    ppg = np.sin(2 * np.pi * 1.2 * t)
    a = R.AcuanUBFCrPPG(ppg, np.zeros_like(t), t)
    x, fs = a.seragam(30.0)
    kisi = t[0] + np.arange(x.size) / fs
    jauh_dari_celah = (kisi < t[899]) | (kisi > t[901])
    assert np.max(np.abs(x - np.sin(2 * np.pi * 1.2 * kisi))[jauh_dari_celah]) < 0.03
    assert abs(kisi[-1] - t[-1]) < 1 / fs
    # Durasi kisi sama dengan durasi rekaman, jadi sampel ke-(k * fs) jatuh pada detik k.
    assert abs(x.size / fs - (t[-1] - t[0])) < 1 / fs


def test_seragam_menolak_fs_salah_dan_waktu_tunggal():
    a = R.AcuanUBFCrPPG(np.ones(3), np.ones(3), np.zeros(3))
    with pytest.raises(ValueError, match="dua cap waktu"):
        a.seragam(30.0)
    with pytest.raises(ValueError, match="dua cap waktu"):
        _ = a.fs
    b = R.AcuanUBFCrPPG(np.ones(3), np.ones(3), np.array([0.0, 0.1, 0.2]))
    with pytest.raises(ValueError, match="fs harus positif"):
        b.seragam(0.0)
