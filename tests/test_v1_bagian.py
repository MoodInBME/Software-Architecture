"""V1: beberapa kalibrasi sekaligus, potongan --bagian, dan penggabungan CSV potongan."""

import csv
import json

import pytest

from scripts.validasi import v1_nme_300w as V


def test_nama_kalibrasi_tunggal_dan_bernama():
    assert V.nama_kalibrasi(["k.json"]) == {"yunet_dlib_kalibrasi": "k.json"}
    assert V.nama_kalibrasi(["afewva=a.json", "300w=b.json"]) == {
        "yunet_dlib_kalibrasi_afewva": "a.json",
        "yunet_dlib_kalibrasi_300w": "b.json",
    }
    with pytest.raises(SystemExit, match="beri nama"):
        V.nama_kalibrasi(["a.json", "b.json"])
    with pytest.raises(SystemExit, match="dua kali"):
        V.nama_kalibrasi(["x=a.json", "x=b.json"])


def test_potong_bagian_menutup_semua_tanpa_tumpang_tindih():
    data = list(range(23))
    potongan = [V.potong_bagian(data, f"{k}/4") for k in range(1, 5)]
    assert sorted(x for p in potongan for x in p) == data
    assert V.potong_bagian(data, None) == data
    for salah in ("0/4", "5/4", "a/b"):
        with pytest.raises(SystemExit):
            V.potong_bagian(data, salah)


def _csv(path, baris):
    kolom = ["gambar", "subset", "kandidat", "ms", "terdeteksi", "cocok", "nme"] + [
        f"nme_{w}" for w in V.WILAYAH
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        for g, k, cocok, nme in baris:
            w.writerow(
                {
                    "gambar": g,
                    "subset": "01_Indoor",
                    "kandidat": k,
                    "ms": 10.0,
                    "terdeteksi": True,
                    "cocok": cocok,
                    "nme": nme,
                    **{f"nme_{x}": nme for x in V.WILAYAH},
                }
            )


def test_gabung_bagian(tmp_path):
    _csv(
        tmp_path / "a.csv",
        [("1.png", "yunet_dlib", True, 0.04), ("2.png", "yunet_dlib", False, 0.5)],
    )
    _csv(tmp_path / "b.csv", [("3.png", "yunet_dlib", True, 0.06)])
    V.gabung_bagian([tmp_path / "a.csv", tmp_path / "b.csv"], tmp_path)
    lap = json.loads((tmp_path / "v1_ringkasan.json").read_text(encoding="utf-8"))
    r = lap["kandidat"]["yunet_dlib"]
    assert r["n"] == 3 and abs(r["nme_rerata_cocok"] - 0.05) < 1e-9
    assert abs(r["persen_cocok"] - 66.67) < 0.01
    _csv(tmp_path / "c.csv", [("3.png", "yunet_dlib", True, 0.06)])
    with pytest.raises(SystemExit, match="tumpang tindih"):
        V.gabung_bagian([tmp_path / "b.csv", tmp_path / "c.csv"], tmp_path)
