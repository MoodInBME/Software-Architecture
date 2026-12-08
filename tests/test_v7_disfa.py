"""Uji V7 DISFA tanpa data: peta 66 ke 68, jendela 3 detik, dan satu putaran latih di CPU."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from scripts.validasi import v7_disfa_au as au
from scripts.validasi.v7_disfa_landmark import HIPOTESIS_HILANG, cocokkan_66_68


def _wajah(rng, n=1):
    """Landmark sintetis (n, 68, 2) dengan sudut mata luar terpisah jelas."""
    lm = rng.uniform(200, 400, (n, 68, 2))
    lm[:, 36] = [250, 300]
    lm[:, 45] = [350, 300]
    return lm


def test_peta_66_ke_68_menemukan_titik_hilang():
    rng = np.random.default_rng(0)
    l68 = _wajah(rng)[0]
    tetap = [i for i in range(68) if i not in HIPOTESIS_HILANG]
    hasil = cocokkan_66_68(l68[tetap] + rng.normal(0, 0.2, (66, 2)), l68)
    assert hasil["ibug_tidak_ada_di_disfa"] == list(HIPOTESIS_HILANG)
    assert hasil["sesuai_hipotesis_tanpa_60_64"]
    assert hasil["peta_semantik"] == tetap


def test_jendela_membuang_frame_gagal_dan_menyamakan_waktu():
    rng = np.random.default_rng(1)
    F = 200
    lm = _wajah(rng, F).astype(np.float32)
    lm[70] = np.nan  # satu frame gagal
    label = np.tile(np.arange(F, dtype=np.float32)[:, None] % 6, (1, 4))
    data, hitung = au.jendela_subjek(lm, label, geser_s=0.5)
    # start 0, 10, ..., 130 (F - 61 = 139); jendela yang memuat frame 70: start 10..70
    assert hitung["jendela_total"] == 14
    assert hitung["jendela_dibuang_frame_gagal"] == 7
    x90, y90 = data["t90"]
    x60, y60 = data["t60"]
    assert x90.shape == (7, 2, 90, 68) and x60.shape == (7, 2, 60, 68)
    assert np.isfinite(x90).all() and np.isfinite(x60).all()
    # jendela pertama (start 0) dipertahankan; label t60 rerata 60 frame, t90 tetangga terdekat
    np.testing.assert_allclose(y60[0], label[0:60].mean(axis=0), rtol=1e-6)
    idx = np.rint(np.arange(90) / 30 * 20).astype(int)
    np.testing.assert_allclose(y90[0], label[idx].mean(axis=0), rtol=1e-6)


def test_satu_putaran_latih_cpu(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    disfa = tmp_path / "DISFA"
    keluaran = tmp_path / "runs"
    (keluaran / "landmark68").mkdir(parents=True)
    for k in range(3):
        sid = f"SN00{k + 1}"
        F = 140
        np.savez_compressed(
            keluaran / "landmark68" / f"{sid}.npz", lm=_wajah(rng, F).astype(np.float32)
        )
        d = disfa / "ActionUnit_Labels" / sid
        d.mkdir(parents=True)
        for a in au.AU:
            (d / f"{sid}_au{a}.txt").write_text(
                "".join(f"{i + 1},{int(rng.integers(0, 6))}\n" for i in range(F))
            )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v7",
            "--disfa",
            str(disfa),
            "--keluaran",
            str(keluaran),
            "--epoch",
            "1",
            "--cpu",
            "--varian",
            "t60",
        ],
    )
    au.main()
    lap = json.loads((keluaran / "v7_au_t60.json").read_text(encoding="utf-8"))
    assert set(lap["gabungan_uji"]) == {"AU1", "AU4", "AU6", "AU12"}
    assert all(np.isfinite(v["mae"]) for v in lap["gabungan_uji"].values())
    assert len(lap["per_lipatan"]) == 3



def test_norm_subjek_dan_bobot_nonnol():
    x = np.random.default_rng(0).normal(3.0, 1.0, (5, 2, 90, 68)).astype(np.float32)
    z = au.norm_subjek(x)
    assert np.allclose(z.mean(axis=(0, 2)), 0.0, atol=1e-5)
    y = np.array([[0, 0, 1, 0], [0, 0, 2, 0], [0, 0, 0, 0], [1, 0, 0, 0]], np.float32)
    w = au.bobot_nonnol(y)
    # AU1: 3 nol, 1 nonnol -> 3; AU4 dan AU12 tanpa nonnol -> batas bawah 1; AU6: 2/2 -> 1
    assert np.allclose(w, [3.0, 1.0, 1.0, 1.0])


def test_putaran_perbaikan_dengan_sufiks(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    disfa = tmp_path / "DISFA"
    keluaran = tmp_path / "runs"
    (keluaran / "landmark68").mkdir(parents=True)
    for k in range(3):
        sid = f"SN00{k + 1}"
        F = 140
        np.savez_compressed(keluaran / "landmark68" / f"{sid}.npz", lm=_wajah(rng, F).astype(np.float32))
        d = disfa / "ActionUnit_Labels" / sid
        d.mkdir(parents=True)
        for a in au.AU:
            (d / f"{sid}_au{a}.txt").write_text("".join(f"{i + 1},{int(rng.integers(0, 6))}\n" for i in range(F)))
    monkeypatch.setattr(
        sys, "argv",
        ["v7", "--disfa", str(disfa), "--keluaran", str(keluaran), "--epoch", "1", "--cpu",
         "--varian", "t60", "--norm-subjek", "--bobot-nonnol", "--seed", "43", "--sufiks", "_perbaikan_s43"],
    )
    au.main()
    lap = json.loads((keluaran / "v7_au_t60_perbaikan_s43.json").read_text(encoding="utf-8"))
    assert lap["norm_subjek"] and lap["bobot_nonnol"] and lap["seed"] == 43 and lap["seed_lipatan"] == 42
    assert lap["per_lipatan"][0]["bobot_nonnol_per_au"] is not None

if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


def test_berkas_lm_disfa_dua_pola_nama(tmp_path):
    from scripts.validasi.v7_disfa_landmark import berkas_lm_disfa

    a = tmp_path / "Landmark_Points" / "SN001" / "frame_lm"
    b = tmp_path / "Landmark_Points" / "SN008" / "tmp_frame_lm"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    (a / "SN001_0000_lm.mat").write_bytes(b"")
    (b / "l00001_lm.mat").write_bytes(b"")
    assert berkas_lm_disfa(tmp_path, "SN001", 0).name == "SN001_0000_lm.mat"
    assert berkas_lm_disfa(tmp_path, "SN008", 0).name == "l00001_lm.mat"
    assert berkas_lm_disfa(tmp_path, "SN008", 1) is None
