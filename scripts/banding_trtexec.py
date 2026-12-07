"""Bandingkan keluaran engine TensorRT FP16 dengan FP32 lewat trtexec, tanpa paket Python TensorRT.

TensorRT 11 menghapus ``--fp16`` dari trtexec: presisi mengikuti tipe di ONNX (strongly typed).
Engine FP16 dibangun dari ONNX FP16 (``stgcn_b3_T90_lipatan0_fp16.onnx`` dari
``scripts/validasi/v6_kuantisasi.py``), engine FP32 dari ONNX FP32. Skrip ini:

1. ``buat``: menulis 100 jendela masukan (100 x 2 x 90 x 68, float32) ke berkas biner untuk
   ``trtexec --loadInputs``. Jendela dibuat dari wajah sintetis layanan inferensi (bukan data
   peserta) lalu dinormalisasi seperti saat inferensi.
2. ``banding``: membaca dua berkas ``trtexec --exportOutput`` (JSON) dan, bila ``--onnx``
   diberikan dan onnxruntime ada, keluaran ONNX Runtime CPU FP32 sebagai acuan. Mencetak
   selisih maksimum dan rerata absolut, lalu menulis JSON ringkasan.

    python -m scripts.banding_trtexec buat --keluaran ~/moodin_runs/jetson/masukan100.bin
    python -m scripts.banding_trtexec banding --fp32 out32.json --fp16 out16.json \
        --onnx ~/moodin_runs/onnx/stgcn_b3_T90_lipatan0_fp32.onnx \
        --masukan ~/moodin_runs/jetson/masukan100.bin --keluaran ~/moodin_runs/jetson/banding_fp16.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

N, C, T, V = 100, 2, 90, 68


def buat_masukan(seed: int = 0) -> np.ndarray:
    from data.preprocessing.affect_windows import normalize_landmarks_seq
    from layanan.inferensi import SumberWajahSimulasi

    sumber = SumberWajahSimulasi(seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(N):
        seq = np.stack([sumber.frame(t / 30.0)[0] for t in range(T)])
        seq = seq * rng.uniform(0.8, 1.2) + rng.normal(
            0, 2.0, seq.shape
        )  # skala dan gerak kecil
        out.append(normalize_landmarks_seq(seq).transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(out), np.float32)


def baca_ekspor(path: str) -> np.ndarray:
    """Keluaran pertama dari JSON ``trtexec --exportOutput`` sebagai larik (N, 2)."""
    data = json.loads(Path(path).expanduser().read_text())
    item = data[0] if isinstance(data, list) else data
    return np.asarray(item["values"], np.float64).reshape(-1, 2)


def selisih(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(a - b)
    return {"maks": round(float(d.max()), 6), "rerata": round(float(d.mean()), 6)}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="perintah", required=True)
    b = sub.add_parser("buat")
    b.add_argument("--keluaran", required=True)
    b.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("banding")
    c.add_argument(
        "--fp32", required=True, help="JSON trtexec --exportOutput engine FP32"
    )
    c.add_argument(
        "--fp16", required=True, help="JSON trtexec --exportOutput engine FP16"
    )
    c.add_argument("--onnx", help="ONNX FP32 untuk acuan ONNX Runtime CPU (opsional)")
    c.add_argument(
        "--masukan", help="berkas biner dari perintah buat (wajib bila --onnx)"
    )
    c.add_argument("--keluaran", required=True)
    args = ap.parse_args()

    if args.perintah == "buat":
        x = buat_masukan(args.seed)
        p = Path(args.keluaran).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        x.tofile(p)
        print(
            f"{p}: {x.shape} float32, {p.stat().st_size} byte. Pakai --shapes=masukan:{N}x{C}x{T}x{V}"
        )
        return

    t32, t16 = baca_ekspor(args.fp32), baca_ekspor(args.fp16)
    lap = {"n_jendela": int(len(t32)), "trt_fp16_vs_trt_fp32": selisih(t16, t32)}
    if args.onnx:
        import onnxruntime as ort

        x = np.fromfile(Path(args.masukan).expanduser(), np.float32).reshape(N, C, T, V)
        s = ort.InferenceSession(
            str(Path(args.onnx).expanduser()), providers=["CPUExecutionProvider"]
        )
        acuan = np.concatenate(
            [s.run(None, {"masukan": x[i : i + 8]})[0] for i in range(0, N, 8)]
        )
        lap["trt_fp32_vs_ort_fp32"] = selisih(t32, acuan)
        lap["trt_fp16_vs_ort_fp32"] = selisih(t16, acuan)
    out = Path(args.keluaran).expanduser()
    out.write_text(json.dumps(lap, indent=1))
    print(json.dumps(lap, indent=1))


if __name__ == "__main__":
    main()
