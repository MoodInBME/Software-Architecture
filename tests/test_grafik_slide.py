"""Uji grafik_slide dengan berkas hasil sintetis (tanpa dataset)."""

from __future__ import annotations

import json
import sys

import numpy as np

from scripts.validasi import grafik_slide as g


def _ringkasan(folder, ars, cv, ca):
    folder.mkdir(parents=True, exist_ok=True)
    d = {
        "parameter": 1000,
        "ringkasan": {
            "ccc_valensi": {"rerata": cv},
            "ccc_arousal": {"rerata": ca},
            "f1_makro": {"rerata": 0.4},
        },
        "per_lipatan": [{"detik_latih": 10.0}] * 5,
    }
    (folder / f"v2_T90_{ars}_ringkasan.json").write_text(json.dumps(d))
    for k in range(5):
        baris = "epoch,rugi_latih,rugi_uji,ccc_valensi_uji,ccc_arousal_uji\n" + "".join(
            f"{e},{1 / e},{1 / e + 0.1},{0.01 * e},{0.02 * e}\n" for e in range(1, 4)
        )
        (folder / f"kurva_T90_{ars}_lipatan{k}.csv").write_text(baris)


def test_grafik_slide(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    for sd in (42, 43, 44):
        for ars in ("u2", "b3", "u6"):
            _ringkasan(g.folder_seed(runs, sd, ars), ars, 0.3 + 0.01 * sd % 3, 0.5)
    (runs / "disfa").mkdir()
    au = {
        f"AU{a}": {"icc31": 0.3, "mae": 0.4, "mae_tebak_rerata_latih": 0.5}
        for a in (1, 4, 6, 12)
    }
    for v in ("t90", "t60"):
        (runs / "disfa" / f"v7_au_{v}.json").write_text(
            json.dumps({"gabungan_uji": au})
        )
    out = tmp_path / "grafik"
    monkeypatch.setattr(sys, "argv", ["g", "--runs", str(runs), "--keluaran", str(out)])
    g.main()
    for nama in ("01_kurva_latih_u4.png", "02_ablasi_3seed.png", "03_disfa_au.png"):
        assert (out / nama).stat().st_size > 10_000
    lap = json.loads((out / "grafik_slide.json").read_text())
    assert lap["ablasi"]["u4"]["n_seed"] == 3
    assert np.isclose(lap["ablasi"]["u4"]["ccc_arousal"]["rerata"], 0.5)
