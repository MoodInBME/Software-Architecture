"""Langkah 2 (laptop atau Jetson): ONNX FP32 ke FP16, masukan dan keluaran tetap float32.

``keep_io_types=True`` membuat masukan dan keluaran tetap float32, sehingga layanan dan
``trtexec --loadInputs`` tidak perlu berubah. Operasi atau node yang tidak stabil di FP16
dibiarkan FP32:

* op bawaan ``onnxconverter_common.float16.DEFAULT_OP_BLOCK_LIST``;
* untuk STC-rPPG, semua node di blok DiTAC (nama node mengandung ``/ditac/``). DiTAC memakai
  CumSum dan interpolasi atas ruang parameter transformasi; di FP16, build TensorRT gagal
  pada node Sub (Half vs Float) dan galat kumulatif CumSum membesar. Log Jetson 7 Des: FP16
  dengan DiTAC FP32 berhasil (91 ms vs 148 ms FP32) pada bobot acak.

Daftar node yang tetap FP32 ditulis ke ``<keluaran>.fp32_nodes.json`` agar bisa diperiksa
dan dibandingkan dengan lapisan engine (misalnya lewat ``trtexec --dumpLayerInfo``).

    python -m scripts.kuantisasi.onnx_fp16 --masukan stcrppg_fp32.onnx \
        --keluaran stcrppg_fp16.onnx --pola-node /ditac/
    python -m scripts.kuantisasi.onnx_fp16 --masukan stgcn_fp32.onnx --keluaran stgcn_fp16.onnx

Untuk INT8 lihat README: kuantisasi dinamis hanya untuk ONNX Runtime CPU, bukan TensorRT.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

POLA_DITAC = "/ditac/"


def node_fp32(model, pola: list[str]) -> list[str]:
    """Nama node yang cocok dengan salah satu pola (regex, dicari di dalam nama)."""
    rx = [re.compile(p) for p in pola]
    return [
        n.name for n in model.graph.node if n.name and any(r.search(n.name) for r in rx)
    ]


def ke_fp16(src: Path, dst: Path, pola: list[str], op_tambahan: list[str]) -> dict:
    import onnx
    from onnxconverter_common import float16

    m = onnx.load(str(src))
    nodes = node_fp32(m, pola)
    ops = list(float16.DEFAULT_OP_BLOCK_LIST) + list(op_tambahan)
    out = float16.convert_float_to_float16(
        m, keep_io_types=True, op_block_list=ops, node_block_list=nodes
    )
    onnx.checker.check_model(out)
    onnx.save(out, str(dst))
    jenis_io = {
        "masukan": [i.type.tensor_type.elem_type for i in out.graph.input],
        "keluaran": [o.type.tensor_type.elem_type for o in out.graph.output],
    }
    info = {
        "sumber": str(src),
        "keluaran": str(dst),
        "pola_node_fp32": pola,
        "op_fp32_tambahan": list(op_tambahan),
        "n_node": len(m.graph.node),
        "n_node_fp32_dari_pola": len(nodes),
        "node_fp32": nodes,
        "io_float32": all(
            t == onnx.TensorProto.FLOAT for v in jenis_io.values() for t in v
        ),
        "ukuran_mb": round(dst.stat().st_size / 1e6, 3),
    }
    Path(str(dst) + ".fp32_nodes.json").write_text(
        json.dumps(info, indent=1), encoding="utf-8"
    )
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--masukan", required=True, type=Path)
    ap.add_argument("--keluaran", required=True, type=Path)
    ap.add_argument(
        "--pola-node",
        nargs="*",
        default=[],
        help=f"regex nama node yang tetap FP32 (STC-rPPG: {POLA_DITAC})",
    )
    ap.add_argument(
        "--op-fp32", nargs="*", default=[], help="tipe op tambahan yang tetap FP32"
    )
    a = ap.parse_args(argv)
    info = ke_fp16(a.masukan, a.keluaran, a.pola_node, a.op_fp32)
    print(json.dumps({k: v for k, v in info.items() if k != "node_fp32"}, indent=1))
    return info


if __name__ == "__main__":
    main()
