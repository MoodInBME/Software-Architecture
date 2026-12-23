"""Fusi naive Bayes data primer (Persamaan 2.5) dengan kelas luaran sintetis, tanpa data peserta."""

import numpy as np
import pytest

from models.fusion.fusi_nb import bandingkan, evaluasi_loso, latih, skor_llr


def test_laplace_tanpa_peluang_nol():
    # Plasebo: stres [2, 0, 0]; TSST: stres [0, 0, 2]. Dengan alpha 1: [3, 1, 1] / 5 dan [1, 1, 3] / 5.
    log_p = latih({"stres": np.array([0, 0, 2, 2])}, np.array([0, 0, 1, 1]), jalur=("stres",))
    np.testing.assert_allclose(np.exp(log_p["stres"]), [[0.6, 0.2, 0.2], [0.2, 0.2, 0.6]])
    assert np.all(np.isfinite(log_p["stres"]))


def test_keputusan_sama_dengan_banding_hasil_kali():
    kelas = {"stres": np.array([0, 1, 2, 2, 1, 0]), "mood": np.array([0, 1, 4, 3, 2, 0])}
    y = np.array([0, 0, 1, 1, 1, 0])
    log_p = latih(kelas, y)
    p = {k: np.exp(v) for k, v in log_p.items()}
    uji = {"stres": np.array([2, 0]), "mood": np.array([4, 0])}
    kali_tsst = p["stres"][1, uji["stres"]] * p["mood"][1, uji["mood"]]
    kali_plasebo = p["stres"][0, uji["stres"]] * p["mood"][0, uji["mood"]]
    np.testing.assert_array_equal(skor_llr(log_p, uji) > 0, kali_tsst > kali_plasebo)


def _tabel(rng, n_subjek=6, n_window=20):
    y, subjek, stres, mood = [], [], [], []
    for s in range(n_subjek):
        for c in (0, 1):
            y += [c] * n_window
            subjek += [s] * n_window
            stres += list(rng.choice(3, n_window, p=[0.7, 0.2, 0.1] if c == 0 else [0.1, 0.2, 0.7]))
            mood += list(rng.integers(0, 5, n_window))  # jalur mood tanpa informasi kondisi
    return {k: np.array(v) for k, v in dict(y=y, subjek=subjek, stres=stres, mood=mood).items()}


def test_loso_fusi_dan_pembanding():
    r = bandingkan(_tabel(np.random.default_rng(0)))
    assert r["fisiologis"]["auroc"] > 0.8 and r["fusi"]["auroc"] > 0.7
    assert r["fusi"]["n_window"] == 240 and r["fusi"]["n_partisipan"] == 6
    assert 0.0 <= r["fusi"]["balanced_accuracy"] <= 1.0


def test_histogram_tidak_memakai_partisipan_test():
    # Hanya partisipan 0 memakai kelas stres 1; di fold-nya kelas itu tidak ada di training,
    # sehingga peluang kedua kondisi sama (alpha saja) dan skornya nol.
    t = {"y": np.array([0, 1, 0, 1, 0, 1]), "subjek": np.array([0, 0, 1, 1, 2, 2]),
         "stres": np.array([1, 1, 0, 2, 0, 2]), "mood": np.zeros(6, int)}
    skor = evaluasi_loso(t, t["y"], t["subjek"], jalur=("stres",))["skor_llr"]
    assert skor[0] == pytest.approx(0.0) and skor[1] == pytest.approx(0.0)


def test_masukan_salah_ditolak():
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="0..2"):
        latih({"stres": np.array([0, 3])}, y, jalur=("stres",))
    with pytest.raises(ValueError, match="kedua kondisi"):
        latih({"stres": np.array([0, 1])}, np.array([1, 1]), jalur=("stres",))
    with pytest.raises(ValueError, match="satu kondisi"):
        evaluasi_loso({"stres": np.array([0, 1, 2])}, np.array([0, 1, 1]),
                      np.array([0, 0, 1]), jalur=("stres",))
