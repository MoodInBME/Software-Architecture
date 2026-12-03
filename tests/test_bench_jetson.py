"""Bagian bench_jetson yang tidak butuh Jetson: urai tegrastats dan ringkasan waktu."""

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
