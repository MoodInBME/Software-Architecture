"""Fusi LR data primer: LR NumPy, AUROC, LOSO, kalibrasi, dan perkalian peluang."""

import numpy as np
import pytest

from models.fusion import fusi_lr as F


def _tabel(n_subjek=20, efek=1.5, seed=0):
    rng = np.random.default_rng(seed)
    baris = {k: [] for k in F.FITUR_FUSI + ("y", "subjek")}
    for s in range(n_subjek):
        for y in (0, 1):
            akut = np.clip(0.3 + 0.2 * y * efek / 1.5 + rng.normal(0, 0.1), 0.01, 0.98)
            ringan = np.clip(0.3 + rng.normal(0, 0.05), 0.01, 0.98 - akut)
            baris["p_akut"].append(akut)
            baris["p_ringan"].append(ringan)
            baris["p_normal"].append(1 - akut - ringan)
            baris["valence"].append(-0.2 * y + rng.normal(0, 0.2))
            baris["arousal"].append(0.3 * y + rng.normal(0, 0.2))
            baris["y"].append(y)
            baris["subjek"].append(f"p{s:02d}")
    return {k: np.asarray(v) for k, v in baris.items()}


def test_auroc_sempurna_acak_dan_seri():
    assert F.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert F.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert F.auroc([0, 1], [0.5, 0.5]) == 0.5
    assert np.isnan(F.auroc([1, 1], [0.2, 0.3]))


def test_regresi_logistik_memisahkan_dan_menolak_y_bukan_biner():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    y = (X[:, 0] - X[:, 1] > 0).astype(int)
    m = F.RegresiLogistik(lam=0.1).latih(X, y)
    assert F.auroc(y, m.peluang(X)) > 0.98
    assert m.w_[1] > 0 > m.w_[2]
    with pytest.raises(ValueError):
        F.RegresiLogistik().latih(X, np.full(200, 2))


def test_loso_partisipan_test_tidak_pernah_di_training():
    t = _tabel()
    r = F.bandingkan(t)
    assert r["fusi"]["n_partisipan"] == 20 and r["fusi"]["n_sesi"] == 40
    assert r["fusi"]["auroc"] > 0.8
    assert 0.0 <= r["fisiologis"]["auroc"] <= 1.0
    assert r["selisih_auroc"] == pytest.approx(r["fusi"]["auroc"] - r["fisiologis"]["auroc"])
    assert r["fisiologis"]["fitur"] == list(F.FITUR_FISIOLOGIS)


def test_loso_tanpa_sinyal_auroc_dekat_setengah():
    t = _tabel(n_subjek=30, efek=0.0, seed=3)
    rng = np.random.default_rng(4)
    for k in ("valence", "arousal"):
        t[k] = rng.normal(size=t[k].size)
    r = F.evaluasi_loso(np.column_stack([t[k] for k in F.FITUR_FUSI]), t["y"], t["subjek"])
    assert 0.25 < r["auroc"] < 0.75


def test_platt_hanya_dari_fold_training():
    t = _tabel(seed=5)
    X = np.column_stack([t[k] for k in F.FITUR_FUSI])
    r = F.evaluasi_loso(X, t["y"], t["subjek"], platt=True)
    p = np.asarray(r["peluang"])
    assert np.all((p > 0) & (p < 1)) and r["auroc"] > 0.7


def test_temperatur_menurunkan_keyakinan_berlebih():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 3, 300)
    benar = np.eye(3)[y] * 2.0
    acak = np.eye(3)[rng.integers(0, 3, 300)] * 2.0
    logit = 4.0 * np.where(rng.random(300)[:, None] < 0.6, benar, acak)
    T = F.cocokkan_temperatur(logit, y)
    assert T > 1.0
    p = F.softmax_temperatur(logit, T)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_agregat_sesi_dan_gabung_kali():
    x = F.agregat_sesi(np.array([[0.2, 0.3, 0.5], [0.4, 0.3, 0.3]]), [0.1, 0.3], [0.5, 0.7])
    assert np.allclose(x, [0.3, 0.3, 0.4, 0.2, 0.6])
    g = F.gabung_kali([0.1, 0.2, 0.7], [0.1, 0.6, 0.1, 0.1, 0.1])
    assert (g["indeks_stres"], g["indeks_mood"]) == (2, 1)
    assert g["keyakinan"] == pytest.approx(0.42)
    with pytest.raises(ValueError):
        F.agregat_sesi(np.zeros((0, 3)), [], [])
