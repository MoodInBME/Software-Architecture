"""V6: ekspor FP32, FP16, INT8 ST-GCN pada data sintetis (tanpa data asli)."""

import argparse

import pytest
import torch
import yaml

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxconverter_common")

from models.st_gcn_graph_tran.train import build_model  # noqa: E402
from scripts.validasi._umum import REPO  # noqa: E402
from scripts.validasi.v6_kuantisasi import stgcn  # noqa: E402
from tests.test_validasi_v2 import _siapkan  # noqa: E402


def test_v6_stgcn_tiga_varian(tmp_path):
    man = _siapkan(tmp_path / "prep")
    cfg = yaml.safe_load((REPO / "models/st_gcn_graph_tran/config.yaml").read_text(encoding="utf-8"))
    cfg["model"]["head_type"] = "va"
    torch.manual_seed(0)
    bobot = tmp_path / "b.pt"
    torch.save({"model": build_model(cfg).state_dict()}, bobot)
    out = tmp_path / "out"
    out.mkdir()
    args = argparse.Namespace(manifest=str(man), T=48, lipatan=0, n_lipatan=3, bobot=str(bobot), ulang=3)
    r = stgcn(args, out)
    for k in ("fp32", "fp16", "int8"):
        assert (out / r[k]["berkas"]).exists() and r[k]["ms_cpu_batch1_median"] > 0
    assert r["fp16"]["ukuran_mb"] < r["fp32"]["ukuran_mb"]
    assert r["int8"]["ukuran_mb"] < r["fp32"]["ukuran_mb"]
    # FP16 hanya membulatkan bobot: keluaran nyaris sama dengan FP32.
    assert r["fp16"]["selisih_maks_vs_fp32"] < 1e-2
    assert r["n_jendela_uji"] > 0
