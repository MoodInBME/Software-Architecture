"""Cocokkan SHA-256 berkas model dengan docs/sumber-model.md.

    python scripts/cek_model.py ~/models/face_detection_yunet_2026may.onnx ~/models/shape_predictor_68_face_landmarks.dat

Keluar dengan kode 1 bila nama berkas tidak dikenal atau SHA-256 berbeda. Isi berkas tidak
pernah dicetak.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

# Sama dengan tabel di docs/sumber-model.md (dicek tests/test_sumber_model.py).
MODEL = {
    "face_detection_yunet_2026may.onnx": (
        229738,
        "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0",
    ),
    "face_detection_yunet_2023mar.onnx": (
        232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_detection_yunet_2022mar.onnx": (
        345478,
        "50ef07f702a31741ca46a4c0d947773b64143b9362780237bf0d427d6c79bab7",
    ),
    "shape_predictor_68_face_landmarks.dat": (
        99693937,
        "fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def periksa(path: Path) -> tuple[bool, str]:
    if path.name not in MODEL:
        return False, f"{path.name}: tidak ada di docs/sumber-model.md"
    if not path.is_file():
        return False, f"{path}: berkas tidak ada"
    ukuran, acuan = MODEL[path.name]
    n = path.stat().st_size
    if n != ukuran:
        return False, f"{path.name}: ukuran {n} byte, seharusnya {ukuran}"
    h = sha256(path)
    if h != acuan:
        return False, f"{path.name}: SHA-256 {h} berbeda dengan sumber resmi {acuan}"
    return True, f"{path.name}: cocok ({h[:12]})"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("berkas", nargs="+", type=Path)
    ok = True
    for p in ap.parse_args(argv).berkas:
        lulus, pesan = periksa(p.expanduser())
        print(("OK   " if lulus else "GAGAL ") + pesan)
        ok &= lulus
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
