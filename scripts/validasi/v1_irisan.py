"""V1 adil: NME beberapa kandidat landmark pada irisan gambar yang wajahnya ditemukan benar oleh semua.

Membandingkan rerata NME dari subset yang berbeda tidak adil: kandidat yang hanya mendeteksi wajah
mudah tampak lebih tepat. Skrip ini membaca ``v1_per_gambar.csv`` hasil ``v1_nme_300w`` (boleh
beberapa berkas dari run berbeda), mengambil gambar yang berstatus ``cocok`` untuk SEMUA kandidat
terpilih, lalu menghitung NME rerata, median, persen di atas 0,08, dan per wilayah pada irisan itu.
Tingkat gagal tiap kandidat atas semua gambar dilaporkan terpisah: tidak terdeteksi, wajah salah
(tidak cocok), dan NME di atas 0,08 pada wajah yang cocok.

    python -m scripts.validasi.v1_irisan ^
        --csv D:/moodin_runs/v1c/v1_per_gambar.csv D:/moodin_runs/v1_s12/gabungan/v1_per_gambar.csv ^
        --kandidat dlib_hog yunet_dlib yunet_dlib_kalibrasi_300w ^
        --keluaran D:/moodin_runs/v1_irisan
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from scripts.validasi._umum import info_lingkungan, pastikan_di_luar_repo, tulis_json
from scripts.validasi.v1_nme_300w import AMBANG, WILAYAH

_trapz = getattr(np, "trapezoid", None) or np.trapz


def baca(
    berkas: list[str], kandidat: list[str]
) -> dict[str, dict[tuple[str, str], dict]]:
    """{kandidat: {(subset, gambar): baris}}. Kandidat yang sama di dua berkas ditolak."""
    out: dict[str, dict] = {k: {} for k in kandidat}
    asal: dict[str, str] = {}
    for b in berkas:
        with open(b, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = r["kandidat"]
                if k not in out:
                    continue
                if asal.setdefault(k, b) != b:
                    raise SystemExit(
                        f"Kandidat {k} ada di {asal[k]} dan {b}; pilih satu berkas per kandidat."
                    )
                out[k][(r["subset"], r["gambar"])] = r
    kosong = [k for k, v in out.items() if not v]
    if kosong:
        raise SystemExit(f"Kandidat {kosong} tidak ada di berkas yang diberikan.")
    kunci = {k: set(v) for k, v in out.items()}
    acuan = next(iter(kunci.values()))
    beda = [k for k, v in kunci.items() if v != acuan]
    if beda:
        raise SystemExit(
            f"Daftar gambar kandidat {beda} berbeda dari kandidat pertama; run tidak sebanding."
        )
    return out


def _bool(v: str) -> bool:
    return v == "True"


def tingkat_gagal(baris: dict) -> dict:
    n = len(baris)
    det = sum(_bool(r["terdeteksi"]) for r in baris.values())
    cocok = [r for r in baris.values() if _bool(r["cocok"])]
    lewat = sum(float(r["nme"]) > AMBANG for r in cocok)
    return {
        "n": n,
        "persen_tidak_terdeteksi": round(100 * (n - det) / n, 2),
        "persen_wajah_salah": round(100 * (det - len(cocok)) / n, 2),
        "persen_nme_di_atas_ambang": round(100 * lewat / n, 2),
        "persen_gagal_total": round(100 * (n - len(cocok) + lewat) / n, 2),
    }


def ringkas_irisan(baris: dict, irisan: list) -> dict:
    e = np.array([float(baris[g]["nme"]) for g in irisan])
    xs = np.linspace(0, AMBANG, 801)
    auc = float(_trapz([(e <= x).mean() for x in xs], xs) / AMBANG)
    return {
        "nme_rerata": round(float(e.mean()), 4),
        "nme_median": round(float(np.median(e)), 4),
        "persen_di_atas_ambang": round(100 * float((e > AMBANG).mean()), 2),
        "auc_0_08": round(auc, 3),
        "per_wilayah_rerata": {
            w: round(float(np.mean([float(baris[g][f"nme_{w}"]) for g in irisan])), 4)
            for w in WILAYAH
        },
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--kandidat", nargs="+", required=True)
    ap.add_argument("--keluaran", required=True)
    args = ap.parse_args()
    data = baca(args.csv, args.kandidat)
    semua = sorted(next(iter(data.values())))
    irisan = [
        g for g in semua if all(_bool(data[k][g]["cocok"]) for k in args.kandidat)
    ]
    if not irisan:
        raise SystemExit(
            "Irisan kosong: tidak ada gambar yang cocok untuk semua kandidat."
        )
    lap = {
        "lingkungan": info_lingkungan(),
        "sumber": args.csv,
        "ambang": AMBANG,
        "n_gambar": len(semua),
        "n_irisan": len(irisan),
        "irisan_per_subset": {
            s: sum(1 for g in irisan if g[0] == s)
            for s in sorted({g[0] for g in semua})
        },
        "irisan": {k: ringkas_irisan(data[k], irisan) for k in args.kandidat},
        "gagal_semua_gambar": {k: tingkat_gagal(data[k]) for k in args.kandidat},
    }
    folder = pastikan_di_luar_repo(args.keluaran)
    tulis_json(folder / "v1_irisan.json", lap)
    print(f"irisan {len(irisan)} dari {len(semua)} gambar")
    for k in args.kandidat:
        print(k, lap["irisan"][k] | {"wilayah": None}, lap["gagal_semua_gambar"][k])


if __name__ == "__main__":
    main()
