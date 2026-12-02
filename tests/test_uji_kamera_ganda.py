"""Bagian uji kamera ganda yang tidak butuh kamera: beban CPU dari /proc/stat dan ringkasan laju."""

from scripts import uji_kamera_ganda as U

STAT_A = """cpu  100 0 50 800 50 0 0 0 0 0
cpu0 50 0 25 400 25 0 0 0 0 0
cpu1 50 0 25 400 25 0 0 0 0 0
intr 12345
"""
STAT_B = """cpu  200 0 100 850 50 0 0 0 0 0
cpu0 150 0 50 400 25 0 0 0 0 0
cpu1 50 0 50 450 25 0 0 0 0 0
"""


def test_proc_stat_dan_persen_sibuk():
    a, b = U.baca_proc_stat(STAT_A), U.baca_proc_stat(STAT_B)
    assert set(a) == {"cpu", "cpu0", "cpu1"}
    p = U.persen_sibuk(a, b)
    # Sistem: sibuk naik 150, total naik 200. cpu0: 125 dari 125. cpu1: 25 dari 75.
    assert p == {"cpu": 75.0, "cpu0": 100.0, "cpu1": 33.3}


def test_ringkas_beban_dan_laju():
    s = [
        {"sistem": 40.0, "per_inti": [80.0, 0.0], "proses": 90.0, "gpu": None, "suhu_c": 50.0},
        {"sistem": 60.0, "per_inti": [100.0, 20.0], "proses": 110.0, "gpu": None, "suhu_c": 52.5},
    ]
    r = U.ringkas_beban(s)
    assert r["cpu_sistem_rerata"] == 50.0 and r["cpu_sistem_maks"] == 60.0
    assert r["per_inti_rerata"] == [90.0, 10.0] and r["gpu_rerata"] is None
    assert r["suhu_maks_c"] == 52.5
    assert U.ringkas_beban([]) == {"n": 0}
    laju = U.StatistikLaju([0.0, 0.033, 0.066, 0.1, 0.2])
    out = laju.ringkas(0.2)
    assert out["n"] == 5 and out["fps"] == 25.0 and out["sela_median_ms"] == 34.0


def test_pipa_csi_memakai_sensor_id():
    assert "sensor-id=1" in U.pipa_csi(1, 640, 480, 30)


def test_mode_imx219_dan_skala_keluaran():
    assert U.ukuran_keluaran("1640x1232@30", 640) == (640, 480)
    assert U.ukuran_keluaran("1280x720@60", 640) == (640, 360)
    p = U.pipa_csi(0, 1280, 720, 60, keluaran=(640, 360))
    assert "width=1280,height=720,framerate=60/1" in p
    assert "format=BGRx,width=640,height=360" in p
    # Tanpa keluaran: pipa lama tidak berubah (dipakai layanan gestur).
    assert "format=BGRx !" in U.pipa_csi(0, 640, 480, 30)
