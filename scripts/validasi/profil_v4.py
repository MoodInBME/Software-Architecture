"""Langkah 1-2 ml-pipeline untuk V4: profil data dan gambar EDA dari CSV fitur HRV, di laptop.

Membaca CSV keluaran ``v4_fitur_ubfcphys`` (hanya jendela valid), lalu menjalankan
``guard.profile`` dan ``guard.eda_figures`` dari ml_pipeline/guard.py (salinan pustaka plugin
ml-pipeline). Satu folder keluaran per panjang jendela, karena KK-JENDELA belum diputuskan:
<runs>/ml_pipeline/j60, j90, j120, masing-masing berisi data_profile.json, figures/01_*.png,
figures/02_*.png, dan PIPELINE.md berisi penjelasan tiap gambar.

Kolom yang ikut: subjek (kelompok LOSO), label, fitur HRV mentah dan selisih baseline (_d),
n_ibi, dan proporsi_ibi_valid. Kolom tugas dan kelompok dibuang karena keduanya menentukan label
secara langsung (pemetaan T1/T2/T3 dan test/ctrl), jadi bukan masukan model.

    python -m scripts.validasi.profil_v4
    python -m scripts.validasi.profil_v4 --varian 256hz --jendela 60 90 120
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.validasi._umum import bawaan, pastikan_di_luar_repo, periksa_isi

BUANG = (
    "tugas",
    "kelompok",
    "valid",
    "alasan",
    "mulai_s",
    "panjang_s",
    "n_puncak",
    "n_ibi_awal",
    "n_luar_rentang",
    "n_artefak",
)


def tabel_profil(csv_path: Path):
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[df["valid"].astype(str) == "True"].drop(
        columns=[c for c in BUANG if c in df.columns]
    )
    return df.dropna(axis=1, how="all").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--v4", default=bawaan("runs", "v4"), help="folder CSV fitur V4")
    ap.add_argument("--keluaran", default=bawaan("runs", "ml_pipeline"))
    ap.add_argument("--jendela", nargs="+", type=int, default=[60, 90, 120])
    ap.add_argument("--sumber", default="bvp")
    ap.add_argument("--baseline", default="t1_awal")
    ap.add_argument("--varian", default="256hz", help="256hz atau asli")
    args = ap.parse_args()
    periksa_isi(args, "v4", "keluaran")

    from ml_pipeline import guard

    akar = pastikan_di_luar_repo(args.keluaran)
    for j in args.jendela:
        csv_path = (
            Path(args.v4)
            / f"fitur_{args.sumber}_{j}s_{args.baseline}_{args.varian}.csv"
        )
        if not csv_path.exists():
            raise SystemExit(f"{csv_path} belum ada. Jalankan v4_fitur_ubfcphys dulu.")
        df = tabel_profil(csv_path)
        if df.empty or df["label"].nunique() < 2:
            print(
                f"j{j}: {len(df)} baris valid, kelas {sorted(df['label'].unique()) if len(df) else []}; profil dilewati."
            )
            continue
        folder = akar / f"j{j}"
        p = guard.profile(df, target="label", group_col="subjek", state_dir=folder)
        gambar = guard.eda_figures(df, target="label", state_dir=folder)
        print(
            f"j{j}: {p['shape']['n_rows']} baris, minoritas {p['target'].get('minority_frac')}, "
            f"{len(gambar)} gambar, tersangka kebocoran {len(p['leakage_suspects'])}"
        )


if __name__ == "__main__":
    main()
