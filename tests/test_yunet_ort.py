"""Dekode YuNet ORT dengan sesi tiruan, dan uji 0 wajah pada gambar hitam dan noise.

Uji berkas model asli dilewati bila ``MOODIN_YUNET_MODEL`` tidak menunjuk berkas 2026may.
"""

import os

import numpy as np
import pytest

from data.preprocessing.yunet_ort import STRIDE, DetektorYuNetORT


class _Masukan:
    name, shape = "input", [1, 3, "height", "width"]


class _Keluaran:
    def __init__(self, name):
        self.name = name


class SesiTiruan:
    """Satu wajah di stride 8, baris 10, kolom 20: kotak 32 x 32 berpusat (164, 84)."""

    def __init__(self, skor=0.9):
        self.skor = skor
        self.nama = [f"{k}_{s}" for k in ("cls", "obj", "bbox", "kps") for s in STRIDE]
        self.masukan_terakhir = None

    def get_inputs(self):
        return [_Masukan()]

    def get_outputs(self):
        return [_Keluaran(n) for n in self.nama]

    def run(self, _, feed):
        x = feed["input"]
        self.masukan_terakhir = x
        H, W = x.shape[2:]
        out = []
        for k in ("cls", "obj", "bbox", "kps"):
            for s in STRIDE:
                n = (H // s) * (W // s)
                d = {"cls": 1, "obj": 1, "bbox": 4, "kps": 10}[k]
                a = np.zeros((1, n, d), np.float32)
                if s == 8:
                    i = 10 * (W // s) + 20
                    if k in ("cls", "obj"):
                        a[0, i, 0] = self.skor
                    elif k == "bbox":
                        a[0, i] = [0.5, 0.5, np.log(4.0), np.log(4.0)]
                    else:
                        a[0, i] = np.tile([0.5, 0.5], 5)
                out.append(a)
        return out


def test_dekode_kotak_titik_dan_skor():
    sesi = SesiTiruan()
    det = DetektorYuNetORT("", (640, 480), sesi=sesi)
    _, f = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert f.shape == (1, 15)
    assert np.allclose(f[0, :4], [148, 68, 32, 32], atol=1e-4)
    assert np.allclose(f[0, 4:6], [164, 84], atol=1e-4)
    assert f[0, 14] == pytest.approx(0.9, abs=1e-6)
    assert sesi.masukan_terakhir.shape == (1, 3, 480, 640)


def test_skor_rendah_tanpa_wajah_dan_padding_kelipatan_32():
    sesi = SesiTiruan(skor=0.5)
    det = DetektorYuNetORT("", (630, 470), sesi=sesi)
    assert det.detect(np.zeros((470, 630, 3), np.uint8)) == (1, None)
    assert sesi.masukan_terakhir.shape == (1, 3, 480, 640)
    with pytest.raises(ValueError):
        det.detect(np.zeros((480, 640, 3), np.uint8))


def test_model_bukan_2023mar_ditolak():
    sesi = SesiTiruan()
    sesi.nama = ["loc", "conf", "iou"]
    with pytest.raises(ValueError, match="2022mar"):
        DetektorYuNetORT("", sesi=sesi)


MODEL = os.environ.get("MOODIN_YUNET_MODEL", "")


@pytest.mark.skipif(
    not MODEL.endswith("2026may.onnx") or not os.path.isfile(MODEL),
    reason="MOODIN_YUNET_MODEL tidak menunjuk face_detection_yunet_2026may.onnx",
)
def test_model_resmi_nol_wajah_pada_hitam_putih_dan_noise():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    det = DetektorYuNetORT(MODEL, (640, 480))
    rng = np.random.default_rng(0)
    gambar = [np.zeros((480, 640, 3), np.uint8), np.full((480, 640, 3), 255, np.uint8)]
    gambar += [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(10)]
    for g in gambar:
        assert det.detect(g)[1] is None
