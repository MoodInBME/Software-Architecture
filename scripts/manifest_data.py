"""Manifest dataset lokal: jumlah berkas, ukuran, dan hash per dataset, plus duplikat lintas folder.

Dataset dibaca dari config/paths.local.yaml (ubfc_rppg, ubfc_phys, w300, afew_va, models).
Folder lain yang perlu dicek duplikatnya, misalnya salinan lama, ditambahkan lewat
``--tambahan``. Berkas tidak diubah dan tidak disalin.

Hash: berkas sampai ``--batas-penuh-mb`` (bawaan 16 MB, cukup untuk semua citra) di-hash
penuh dengan sha1. Berkas lebih besar, yaitu video, diberi sidik: sha1 dari ukuran, 1 MB pertama,
dan 1 MB terakhir. Sidik cukup untuk menemukan salinan, tetapi dua video berbeda dengan awal dan
akhir identik akan dianggap sama; ``--hash-penuh`` menghapus batas itu.

    python -m scripts.manifest_data --tambahan D:/300w_latih D:/300w_cropped

Keluaran: <runs>/manifest_data.json (ringkasan) dan <runs>/manifest_data_berkas.csv (per berkas).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

from scripts.validasi._umum import (
    baca_jalur,
    info_lingkungan,
    pastikan_di_luar_repo,
    tulis_json,
)

DATASET = ("ubfc_rppg", "ubfc_phys", "w300", "afew_va", "models")
SATU_MB = 1 << 20


def hash_berkas(path: Path, batas_penuh: int) -> tuple[str, str]:
    """(hash, jenis): 'penuh' untuk berkas sampai batas_penuh byte, 'sidik' untuk yang lebih besar."""
    ukuran = path.stat().st_size
    h = hashlib.sha1()
    with open(path, "rb") as f:
        if ukuran <= batas_penuh:
            for blok in iter(lambda: f.read(SATU_MB), b""):
                h.update(blok)
            return h.hexdigest(), "penuh"
        h.update(str(ukuran).encode())
        h.update(f.read(SATU_MB))
        f.seek(-SATU_MB, os.SEEK_END)
        h.update(f.read(SATU_MB))
    return h.hexdigest(), "sidik"


def pindai(nama: str, root: Path, batas_penuh: int) -> list[dict]:
    baris = []
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            p = Path(dirpath) / fn
            try:
                h, jenis = hash_berkas(p, batas_penuh)
            except OSError as e:
                print(f"  dilewati {p}: {e}")
                continue
            baris.append(
                {
                    "dataset": nama,
                    "path": str(p),
                    "relatif": str(p.relative_to(root)).replace("\\", "/"),
                    "bytes": p.stat().st_size,
                    "hash": h,
                    "jenis_hash": jenis,
                }
            )
    return baris


def ringkas_dataset(nama: str, root: Path, baris: list[dict]) -> dict:
    agregat = hashlib.sha1()
    for b in sorted(baris, key=lambda b: b["relatif"]):
        agregat.update(f"{b['relatif']}\t{b['hash']}\n".encode())
    per_ekstensi = Counter(
        Path(b["relatif"]).suffix.lower() or "(tanpa)" for b in baris
    )
    return {
        "root": str(root),
        "n_berkas": len(baris),
        "total_gb": round(sum(b["bytes"] for b in baris) / 1e9, 3),
        "per_ekstensi": dict(per_ekstensi.most_common()),
        "n_hash_sidik": sum(b["jenis_hash"] == "sidik" for b in baris),
        "hash_dataset": agregat.hexdigest(),
    }


def cari_duplikat(baris: list[dict], min_bytes: int) -> dict:
    """Kelompok berkas berisi sama. Lintas folder = muncul di lebih dari satu dataset atau folder tambahan."""
    per_hash = defaultdict(list)
    for b in baris:
        if b["bytes"] >= min_bytes:
            per_hash[b["hash"]].append(b)
    lintas, dalam = [], 0
    for kelompok in per_hash.values():
        if len(kelompok) < 2:
            continue
        if len({b["dataset"] for b in kelompok}) > 1:
            lintas.append(kelompok)
        else:
            dalam += len(kelompok) - 1
    pasangan = Counter(" <-> ".join(sorted({b["dataset"] for b in k})) for k in lintas)
    return {
        "n_kelompok_lintas": len(lintas),
        "n_berkas_lintas": sum(len(k) for k in lintas),
        "pasangan_dataset": dict(pasangan.most_common()),
        "contoh_lintas": [[b["path"] for b in k] for k in lintas[:10]],
        "n_salinan_dalam_dataset": dalam,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--tambahan", nargs="*", default=[], help="folder lain yang dicek duplikatnya"
    )
    ap.add_argument("--dataset", nargs="*", default=list(DATASET), choices=DATASET)
    ap.add_argument("--batas-penuh-mb", type=float, default=16.0)
    ap.add_argument(
        "--hash-penuh",
        action="store_true",
        help="hash penuh untuk semua ukuran (lambat untuk video)",
    )
    ap.add_argument("--min-bytes-duplikat", type=int, default=1024)
    args = ap.parse_args()

    jalur = baca_jalur()
    if "runs" not in jalur:
        raise SystemExit("Kunci runs belum diisi di config/paths.local.yaml.")
    keluar = pastikan_di_luar_repo(str(jalur["runs"]))
    batas = float("inf") if args.hash_penuh else int(args.batas_penuh_mb * SATU_MB)
    sumber = [(n, jalur[n]) for n in args.dataset if n in jalur]
    sumber += [(f"tambahan:{Path(t).name}", Path(t)) for t in args.tambahan]
    semua, ringkasan = [], {}
    for nama, root in sumber:
        if not root.exists():
            ringkasan[nama] = {"root": str(root), "galat": "folder tidak ada"}
            print(f"{nama}: {root} tidak ada")
            continue
        baris = pindai(nama, root, batas)
        ringkasan[nama] = ringkas_dataset(nama, root, baris)
        semua += baris
        print(
            nama,
            {k: ringkasan[nama][k] for k in ("n_berkas", "total_gb", "n_hash_sidik")},
        )
    dup = cari_duplikat(semua, args.min_bytes_duplikat)
    if dup["n_kelompok_lintas"]:
        print(
            f"PERINGATAN: {dup['n_berkas_lintas']} berkas dalam {dup['n_kelompok_lintas']} kelompok "
            f"berisi sama lintas folder: {dup['pasangan_dataset']}"
        )
    tulis_json(
        keluar / "manifest_data.json",
        {
            "lingkungan": info_lingkungan(),
            "batas_penuh_mb": None if args.hash_penuh else args.batas_penuh_mb,
            "dataset": ringkasan,
            "duplikat": dup,
        },
    )
    with open(
        keluar / "manifest_data_berkas.csv", "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(
            f, fieldnames=["dataset", "relatif", "bytes", "hash", "jenis_hash", "path"]
        )
        w.writeheader()
        w.writerows(semua)


if __name__ == "__main__":
    main()
