"""Kalibrasi kotak YuNet ke gaya kotak HOG dlib (T1.2): pemasangan, penerapan, dan pemisahan data."""

import json

import numpy as np
import pytest

from scripts.validasi import v1_kalibrasi_yunet as K


def _kotak_acak(rng, n):
    out = []
    for _ in range(n):
        x, y = rng.uniform(50, 400, 2)
        w = rng.uniform(80, 250)
        h = w * rng.uniform(1.1, 1.3)
        out.append((x, y, x + w, y + h))
    return out


def test_pasang_memulihkan_parameter_yang_diketahui():
    rng = np.random.default_rng(0)
    benar = {"dx": 0.02, "dy": 0.12, "sw": 0.9, "sh": 0.75}
    yu = _kotak_acak(rng, 200)
    pasangan = [(b, K.terapkan(b, benar)) for b in yu]
    # Sepuluh persen pasangan rusak: median harus tetap dekat parameter benar.
    for i in range(0, 200, 10):
        pasangan[i] = (pasangan[i][0], (0.0, 0.0, 10.0, 10.0))
    hasil = K.pasang(pasangan)
    for k, v in benar.items():
        assert abs(hasil[k] - v) < 0.02, (k, hasil[k])
    assert hasil["n_pasangan"] == 200
    assert hasil["sw_iqr"][0] <= hasil["sw"] <= hasil["sw_iqr"][1]


def test_terapkan_identitas_tidak_mengubah_kotak():
    b = (10.0, 20.0, 110.0, 150.0)
    assert np.allclose(K.terapkan(b, {"dx": 0, "dy": 0, "sw": 1, "sh": 1}), b)


def test_pasang_menolak_pasangan_terlalu_sedikit():
    with pytest.raises(ValueError, match="minimal 20"):
        K.pasang([((0, 0, 10, 10), (0, 0, 10, 10))] * 5)


def test_kotak_cocok_memakai_iou_minimum():
    gt = (100.0, 100.0, 200.0, 220.0)
    jauh = (400.0, 400.0, 500.0, 520.0)
    dekat = (105.0, 110.0, 205.0, 225.0)
    assert K.kotak_cocok([jauh, dekat], gt) == dekat
    assert K.kotak_cocok([jauh], gt) is None


def test_daftar_latih_menolak_folder_uji(tmp_path):
    for sub in (
        "lfpw/trainset",
        "lfpw/testset",
        "afw",
        "300w/01_Indoor",
        "300w/02_Outdoor",
        "ibug",
    ):
        d = tmp_path / sub
        d.mkdir(parents=True)
        (d / "a.pts").write_text("x")
        (d / "a.jpg").write_bytes(b"")
    nama = sorted(
        str(p.parent.relative_to(tmp_path)).replace("\\", "/")
        for p, _ in K.daftar_latih(tmp_path)
    )
    assert nama == ["afw", "lfpw/trainset"]


def test_baca_kalibrasi_menolak_kunci_hilang(tmp_path):
    p = tmp_path / "k.json"
    p.write_text(json.dumps({"dx": 0.0, "dy": 0.1}))
    with pytest.raises(ValueError, match="sw"):
        K.baca_kalibrasi(p)
    p.write_text(json.dumps({"dx": 0.0, "dy": 0.1, "sw": 1.0, "sh": 0.8}))
    assert K.baca_kalibrasi(p)["sh"] == 0.8


def _citra_uji(root, isi_per_berkas):
    d = root / "300W" / "01_Indoor"
    d.mkdir(parents=True)
    for nama, isi in isi_per_berkas.items():
        (d / f"{nama}.png").write_bytes(isi)
        (d / f"{nama}.pts").write_text("x")


def test_penjaga_hash_menangkap_salinan_di_folder_lain(tmp_path):
    _citra_uji(tmp_path / "uji", {"indoor_001": b"citra-uji-1", "indoor_002": b"citra-uji-2"})
    salinan = tmp_path / "300w_latih"  # nama folder tidak memuat 01_Indoor
    salinan.mkdir()
    (salinan / "indoor_001.png").write_bytes(b"citra-uji-1")
    (salinan / "wajah_lain.png").write_bytes(b"citra-latih")
    hu = K.hash_uji(tmp_path / "uji")
    sama = K.tumpang_tindih(sorted(salinan.glob("*.png")), hu)
    assert [a.name for a, _ in sama] == ["indoor_001.png"]
    with pytest.raises(SystemExit, match="1 citra latih identik"):
        K.tolak_bila_bocor(sorted(salinan.glob("*.png")), hu)
    K.tolak_bila_bocor([salinan / "wajah_lain.png"], hu)
    # Salinan yang isinya berubah tetapi namanya sama tetap ditolak.
    (salinan / "indoor_002.png").write_bytes(b"citra-uji-2 disimpan ulang")
    assert K.tumpang_tindih([salinan / "indoor_002.png"], hu) == []
    with pytest.raises(SystemExit, match="bernama sama"):
        K.tolak_bila_bocor([salinan / "indoor_002.png"], hu)


def test_hash_uji_menolak_root_tanpa_citra_uji(tmp_path):
    with pytest.raises(SystemExit, match="01_Indoor"):
        K.hash_uji(tmp_path)


def _klip_afew(root, aktor, vid, n_frame=5, n_titik=68):
    d = root / vid[:2] / vid
    d.mkdir(parents=True)
    frames = {}
    for i in range(n_frame):
        k = f"{i:05d}"
        (d / f"{k}.png").write_bytes(f"{vid}-{k}".encode())
        frames[k] = {"landmarks": [[float(i), float(j)] for j in range(n_titik)], "valence": 0.0, "arousal": 0.0}
    (d / f"{vid}.json").write_text(json.dumps({"actor": aktor, "video_id": vid, "frames": frames}))


def test_daftar_afewva_satu_frame_per_klip_bergiliran_aktor(tmp_path):
    for vid, aktor in (("01001", "A"), ("01002", "A"), ("01003", "A"), ("01004", "B"), ("01005", "C")):
        _klip_afew(tmp_path, aktor, vid)
    semua = K.daftar_afewva(tmp_path, maks=100)
    assert len(semua) == 5  # satu frame per klip, tidak lebih
    assert all(p.name == "00002.png" for p, _, _ in semua)  # frame tengah
    tiga = K.daftar_afewva(tmp_path, maks=3, seed=1)
    assert sorted(a for _, _, a in tiga) == ["A", "B", "C"]
    assert tiga[0][1].shape == (68, 2)


def test_daftar_afewva_menolak_landmark_bukan_68(tmp_path):
    _klip_afew(tmp_path, "A", "01001", n_titik=49)
    with pytest.raises(SystemExit, match="diharapkan"):
        K.daftar_afewva(tmp_path, maks=10)


def test_tandai_tidak_sah_dan_baca_menolak(tmp_path):
    p = tmp_path / "kalibrasi_yunet_dlib.json"
    p.write_text(json.dumps({"dx": 0.0, "dy": 0.04, "sw": 1.1, "sh": 0.83, "n_pasangan": 522}))
    hasil = K.tandai_tidak_sah(p)
    assert hasil["status"] == K.STATUS_TIDAK_SAH and hasil["n_pasangan"] == 522
    assert json.loads(p.read_text())["dx"] == 0.0
    with pytest.raises(ValueError, match="tidak sah"):
        K.baca_kalibrasi(p)
