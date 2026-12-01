"""V1 irisan: NME dihitung hanya pada gambar yang cocok untuk semua kandidat."""

import csv
import json

import pytest

from scripts.validasi import v1_irisan as I
from scripts.validasi.v1_nme_300w import WILAYAH


def _tulis(path, baris):
    kolom = ["gambar", "subset", "kandidat", "terdeteksi", "cocok", "nme"] + [
        f"nme_{w}" for w in WILAYAH
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        for g, k, det, cocok, nme in baris:
            w.writerow(
                {
                    "gambar": g,
                    "subset": "01_Indoor",
                    "kandidat": k,
                    "terdeteksi": det,
                    "cocok": cocok,
                    "nme": nme,
                }
                | {f"nme_{x}": nme for x in WILAYAH}
            )


def test_irisan_dan_tingkat_gagal(tmp_path, monkeypatch):
    _tulis(
        tmp_path / "a.csv",
        [
            ("1", "hog", True, True, 0.04),
            ("2", "hog", False, False, "nan"),
            ("3", "hog", True, True, 0.10),
        ],
    )
    _tulis(
        tmp_path / "b.csv",
        [
            ("1", "yu", True, True, 0.06),
            ("2", "yu", True, True, 0.05),
            ("3", "yu", True, True, 0.07),
        ],
    )
    keluar = tmp_path / "hasil"
    monkeypatch.setattr(
        "sys.argv",
        [
            "v1",
            "--csv",
            str(tmp_path / "a.csv"),
            str(tmp_path / "b.csv"),
            "--kandidat",
            "hog",
            "yu",
            "--keluaran",
            str(keluar),
        ],
    )
    I.main()
    lap = json.loads((keluar / "v1_irisan.json").read_text(encoding="utf-8"))
    assert lap["n_irisan"] == 2  # gambar 2 tidak terdeteksi HOG
    assert lap["irisan"]["hog"]["nme_rerata"] == pytest.approx(0.07)
    assert lap["irisan"]["yu"]["nme_rerata"] == pytest.approx(0.065)
    g = lap["gagal_semua_gambar"]["hog"]
    assert g["persen_tidak_terdeteksi"] == pytest.approx(33.33) and g[
        "persen_gagal_total"
    ] == pytest.approx(66.67)


def test_menolak_run_tidak_sebanding(tmp_path):
    _tulis(tmp_path / "a.csv", [("1", "hog", True, True, 0.04)])
    _tulis(tmp_path / "b.csv", [("2", "yu", True, True, 0.04)])
    with pytest.raises(SystemExit, match="berbeda"):
        I.baca([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")], ["hog", "yu"])
    with pytest.raises(SystemExit, match="tidak ada"):
        I.baca([str(tmp_path / "a.csv")], ["hog", "x"])
