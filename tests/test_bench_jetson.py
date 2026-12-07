"""Bagian bench_jetson yang tidak butuh Jetson: urai tegrastats dan ringkasan waktu."""

import numpy as np

from scripts import bench_jetson as B

BARIS = ("12-03-2026 10:00:00 RAM 3120/7620MB (lfb 2x4MB) SWAP 0/3810MB CPU [12%@1510,5%@1510] "
         "GR3D_FREQ 0% cpu@48.5C soc2@47.1C tj@49.0C VDD_IN 6200mW/6100mW VDD_CPU_GPU_CV 1500mW/1400mW")


def test_urai_tegrastats():
    d = B.urai_tegrastats(BARIS)
    assert d == {"ram_mb": 3120, "ram_total_mb": 7620, "suhu_maks_c": 49.0, "daya_mw": 6200}
    assert B.urai_tegrastats("baris lain") == {"ram_mb": None, "ram_total_mb": None, "suhu_maks_c": None, "daya_mw": None}


def test_ringkas():
    r = B.ringkas_tegrastats([B.urai_tegrastats(BARIS), {**B.urai_tegrastats(BARIS), "daya_mw": 7000}])
    assert r["daya_maks_mw"] == 7000 and r["daya_rerata_mw"] == 6600 and r["ram_maks_mb"] == 3120
    assert B.ringkas_ms([]) == {"n": 0}
    assert B.ringkas_ms([1.0, 2.0, 3.0])["median"] == 2.0


def test_potong_wajah_melewati_kotak_kosong_dan_nan():
    from scripts.bench_jetson import potong_wajah

    rgb = np.zeros((480, 640, 3), np.uint8)
    lm = np.array([[100.0, 100.0], [200.0, 220.0]])
    assert potong_wajah(rgb, lm).shape == (120, 100, 3)
    assert potong_wajah(rgb, lm + [700, 0]) is None  # seluruhnya di luar frame
    assert potong_wajah(rgb, np.full((68, 2), np.nan)) is None
    assert potong_wajah(rgb, None) is None
    sebagian = potong_wajah(rgb, np.array([[-30.0, 400.0], [50.0, 520.0]]))
    assert sebagian.shape == (80, 50, 3)  # dijepit ke batas frame


def test_banding_trtexec(tmp_path, monkeypatch):
    import json
    import sys

    from scripts import banding_trtexec as bt

    x = bt.buat_masukan()
    assert x.shape == (100, 2, 90, 68) and x.dtype == np.float32 and np.isfinite(x).all()
    v = np.random.default_rng(0).normal(size=(100, 2))
    for nama, isi in (("a.json", v), ("b.json", v + 1e-3)):
        (tmp_path / nama).write_text(json.dumps([{"name": "keluaran", "dimensions": "100x2", "values": isi.ravel().tolist()}]))
    monkeypatch.setattr(sys, "argv", ["b", "banding", "--fp32", str(tmp_path / "a.json"), "--fp16", str(tmp_path / "b.json"), "--keluaran", str(tmp_path / "o.json")])
    bt.main()
    lap = json.loads((tmp_path / "o.json").read_text())
    assert abs(lap["trt_fp16_vs_trt_fp32"]["maks"] - 1e-3) < 1e-9
