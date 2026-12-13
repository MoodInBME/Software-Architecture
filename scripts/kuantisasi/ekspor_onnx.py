"""Langkah 1 (laptop): ekspor checkpoint PyTorch ke ONNX FP32, batch 1, opset 17.

Memakai fungsi model dan ekspor yang sama dengan V5 (``scripts/validasi/v5_ekspor_onnx.py``),
sehingga nama masukan ``masukan`` dan keluaran ``keluaran`` sama dengan layanan Jetson.
Tanpa ``--bobot`` model berbobot acak, hanya untuk uji waktu (hasilnya bukan model terlatih).

    python -m scripts.kuantisasi.ekspor_onnx --model stcrppg \
        --bobot D:/moodin_runs/s19/stc_ckpt/best_model.pt --keluaran D:/moodin_runs/kuantisasi
    python -m scripts.kuantisasi.ekspor_onnx --model stgcn \
        --bobot D:/moodin_runs/v2_b3/T90/lipatan0.pt --keluaran D:/moodin_runs/kuantisasi

Keluaran: ``<nama>_fp32.onnx`` dan ``<nama>_fp32.json`` (bentuk, selisih PyTorch vs ORT,
SHA-256 berkas). Folder keluaran harus di luar repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main(argv=None):
    from scripts.validasi import v5_ekspor_onnx as v5
    from scripts.validasi._umum import pastikan_di_luar_repo

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", choices=("stgcn", "stcrppg"), required=True)
    ap.add_argument(
        "--bobot", help="checkpoint .pt; tanpa ini bobot acak (uji waktu saja)"
    )
    ap.add_argument("--nama", help="nama berkas tanpa akhiran (bawaan: nama model)")
    ap.add_argument("--keluaran", required=True)
    a = ap.parse_args(argv)
    folder = pastikan_di_luar_repo(a.keluaran)
    torch.manual_seed(0)
    if a.model == "stgcn":
        m, x = v5.model_stgcn(a.bobot)
        m = v5._KeluaranVA(m)
    else:
        m, x = v5.model_stcrppg(a.bobot)
    nama = (a.nama or a.model) + "_fp32"
    lap = v5.ekspor(nama, m, x, folder)
    lap.update(
        model=a.model,
        bobot=a.bobot,
        bobot_terlatih=bool(a.bobot),
        opset=v5.OPSET,
        sha256=sha256(Path(lap["berkas"])),
    )
    (folder / f"{nama}.json").write_text(json.dumps(lap, indent=1), encoding="utf-8")
    print(json.dumps(lap, indent=1))
    return lap


if __name__ == "__main__":
    main()
