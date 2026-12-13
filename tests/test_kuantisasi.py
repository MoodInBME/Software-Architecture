"""Template kuantisasi: FP16 dengan node DiTAC tetap FP32, banding keluaran, skema, skrip engine."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxconverter_common")
ort = pytest.importorskip("onnxruntime")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from scripts.kuantisasi import banding_keluaran as B  # noqa: E402
from scripts.kuantisasi import onnx_fp16 as F  # noqa: E402

AKAR = Path(__file__).resolve().parents[1] / "scripts" / "kuantisasi"


def _onnx_kecil(path: Path):
    rng = np.random.default_rng(0)
    W = numpy_helper.from_array(rng.normal(size=(8, 8)).astype(np.float32), "W")
    ax = numpy_helper.from_array(np.array(1, np.int64), "ax")
    nodes = [
        helper.make_node("MatMul", ["masukan", "W"], ["h"], name="/blok/MatMul"),
        helper.make_node("CumSum", ["h", "ax"], ["c"], name="/blok/ditac/CumSum"),
        helper.make_node("Relu", ["c"], ["keluaran"], name="/blok/Relu"),
    ]
    g = helper.make_graph(
        nodes,
        "kecil",
        [helper.make_tensor_value_info("masukan", TensorProto.FLOAT, [1, 4, 8])],
        [helper.make_tensor_value_info("keluaran", TensorProto.FLOAT, [1, 4, 8])],
        [W, ax],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 8
    onnx.save(m, str(path))


def test_fp16_node_ditac_tetap_fp32_io_float32(tmp_path):
    src, dst = tmp_path / "m_fp32.onnx", tmp_path / "m_fp16.onnx"
    _onnx_kecil(src)
    info = F.ke_fp16(src, dst, [F.POLA_DITAC], [])
    assert info["node_fp32"] == ["/blok/ditac/CumSum"] and info["io_float32"]
    assert (
        json.loads(Path(str(dst) + ".fp32_nodes.json").read_text())[
            "n_node_fp32_dari_pola"
        ]
        == 1
    )
    x = [
        np.random.default_rng(1).normal(size=(1, 4, 8)).astype(np.float32)
        for _ in range(5)
    ]
    hasil = B.bandingkan(
        "stcrppg_tanpa_hr", B.jalan_onnx(str(src), x), B.jalan_onnx(str(dst), x)
    )
    assert hasil["selisih_maks"] < 0.05 and hasil["n_masukan"] == 5


def test_bandingkan_stgcn_ccc_dan_bentuk_beda():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(100, 2))
    r = B.bandingkan("stgcn", a, a + rng.normal(0, 1e-3, a.shape))
    assert (
        r["ccc_terhadap_fp32"]["valence"] > 0.999 and r["delta_ccc"]["arousal"] < 1e-3
    )
    with pytest.raises(ValueError):
        B.bandingkan("stgcn", a, a[:50])


def test_bandingkan_stcrppg_delta_hr():
    t = np.arange(128) / 30.0
    a = np.stack([np.sin(2 * np.pi * 1.2 * t)] * 3)
    r = B.bandingkan("stcrppg", a, a + 1e-4)
    assert r["delta_hr_bpm"]["maks"] < 1.0


def test_masukan_sintetis_dan_skema(tmp_path):
    B.tulis_masukan("stgcn", tmp_path, 3, 0)
    xs = B.baca_masukan(tmp_path, "stgcn")
    assert len(xs) == 3 and xs[0].shape == (1, 2, 90, 68)
    k = B.klip_stcrppg(np.random.default_rng(0))
    assert k.shape == (1, 3, 128, 128, 128) and 0 <= k.min() and k.max() <= 1
    skema = json.loads((AKAR / "skema_hasil.json").read_text(encoding="utf-8"))
    assert {"selisih_maks", "selisih_mean", "n_masukan"} <= set(skema["required"])


def test_bangun_engine_tanpa_fp16_dan_lulus_bash_n():
    teks = (AKAR / "bangun_engine.sh").read_text(encoding="utf-8")
    perintah = [b for b in teks.splitlines() if not b.lstrip().startswith("#")]
    assert not any("--fp16" in b for b in perintah)
    # Di Windows, "bash" biasanya WSL yang tidak bisa membaca jalur C:\...; cek sintaks hanya di Linux.
    if os.name != "nt" and shutil.which("bash"):
        subprocess.run(["bash", "-n", str(AKAR / "bangun_engine.sh")], check=True)
