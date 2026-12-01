"""V3b: CHROM pada UBFC-rPPG DATASET_2, MAE dan RMSE HR per subjek terhadap PPG kontak.

Pasangan V3 (CHROM pada UBFC-Phys). Video dibaca frame demi frame; hanya rerata RGB ROI kulit
yang disimpan di memori. HR rPPG dan HR acuan dihitung dengan estimator yang sama
(``rPPGProcessor.estimate_bpm``) per jendela ``--jendela-s`` detik tanpa tumpang tindih, dengan
jendela disejajarkan menurut waktu. PPG acuan dicuplik ulang ke fps video dari cap waktunya
(``AcuanUBFCrPPG.seragam``), karena cap waktu berkas tidak seragam dan di 9 dari 42 subjek ada
cap waktu ganda. Data tetap di laptop; keluaran hanya angka.

    python -m scripts.validasi.v3b_chrom_ubfcrppg
    python -m scripts.validasi.v3b_chrom_ubfcrppg --subjek subject1 subject3 --jendela-s 30

Keluaran: <runs>/v3b/v3b_per_jendela.csv dan v3b_ringkasan.json.
"""

from __future__ import annotations

import argparse
import csv
import time

import numpy as np

from data.loaders.ubfc_rppg import baca_ground_truth, daftar_subjek
from data.preprocessing.chrom import chrom
from models.stc_rppg.postprocessing import rPPGProcessor
from scripts.validasi._umum import (
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    periksa_isi,
    tulis_json,
)


BATAS_FRAME_TERBACA = 0.99


def hr_jendela(
    rppg: np.ndarray, fs_rppg: float, ppg: np.ndarray, fs_ppg: float, jendela_s: float
) -> list[dict]:
    """HR rPPG dan HR acuan per jendela waktu yang sama."""
    pr, pa = rPPGProcessor(fps=fs_rppg), rPPGProcessor(fps=fs_ppg)
    durasi = min(len(rppg) / fs_rppg, len(ppg) / fs_ppg)
    out = []
    for k in range(int(durasi // jendela_s)):
        a, b = k * jendela_s, (k + 1) * jendela_s
        hr_r = pr.estimate_bpm(rppg[int(a * fs_rppg) : int(b * fs_rppg)])
        hr_a = pa.estimate_bpm(ppg[int(a * fs_ppg) : int(b * fs_ppg)])
        out.append(
            {
                "mulai_s": a,
                "hr_rppg": round(hr_r, 2),
                "hr_acuan": round(hr_a, 2),
                "galat": round(hr_r - hr_a, 2),
            }
        )
    return out


def ringkas(baris: list[dict]) -> dict:
    if not baris:
        return {"n_jendela": 0}
    e = np.array([b["galat"] for b in baris], dtype=np.float64)
    return {
        "n_jendela": int(e.size),
        "mae_bpm": round(float(np.abs(e).mean()), 2),
        "rmse_bpm": round(float(np.sqrt((e**2).mean())), 2),
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--root", default=bawaan("ubfc_rppg"), help="folder DATASET_2")
    ap.add_argument("--keluaran", default=bawaan("runs", "v3b"))
    ap.add_argument("--subjek", nargs="*", help="mis. subject1 subject3 (bawaan semua)")
    ap.add_argument("--jendela-s", type=float, default=30.0)
    args = ap.parse_args()
    periksa_isi(args, "root", "keluaran")

    from scripts.validasi.v3_chrom_ubfcphys import rgb_streaming

    folder = pastikan_di_luar_repo(args.keluaran)
    daftar = daftar_subjek(args.root)
    if args.subjek:
        daftar = [d for d in daftar if d[0] in set(args.subjek)]
    if not daftar:
        raise SystemExit(
            f"Tidak ada subjectN berisi vid.avi dan ground_truth.txt di {args.root}."
        )
    semua, lap = (
        [],
        {
            "lingkungan": info_lingkungan(),
            "jendela_s": args.jendela_s,
            "per_subjek": {},
        },
    )
    for nama, vid, gt in daftar:
        t0 = time.perf_counter()
        try:
            acuan = baca_ground_truth(gt)
        except ValueError as e:
            # Satu berkas rusak atau terbaca sebagian tidak boleh menggagalkan 41 subjek lain.
            lap["per_subjek"][nama] = {"n_jendela": 0, "status": "acuan_gagal", "galat": str(e)}
            print(f"{nama}: acuan gagal dibaca, subjek dilewati. {e}")
            continue
        rgb, fps = rgb_streaming(str(vid))
        info = {
            "fps": round(fps, 3),
            "fs_acuan_berkas": round(acuan.fs, 3),
            "n_cap_waktu_ganda": acuan.n_duplikat,
            "celah_maks_acuan_s": round(acuan.celah_maks_s, 3),
            "frame_video": int(rgb.shape[0]),
            "sampel_acuan": int(acuan.t.size),
        }
        # Di DATASET_2 satu sampel acuan dicatat per frame. Frame terbaca jauh lebih sedikit
        # berarti pembacaan video terputus (pernah terjadi lewat folder jaringan), bukan data asli.
        if rgb.shape[0] < BATAS_FRAME_TERBACA * acuan.t.size:
            lap["per_subjek"][nama] = {
                "n_jendela": 0,
                "status": "video_terpotong",
                **info,
            }
            print(
                f"{nama}: hanya {rgb.shape[0]} dari {acuan.t.size} frame terbaca; "
                "subjek dilewati. Jalankan ulang subjek ini."
            )
            continue
        # Acuan dicuplik ulang ke fps video: cap waktu berkas tidak seragam dan kadang ganda.
        ppg_seragam, fs_acuan = acuan.seragam(fps)
        baris = hr_jendela(chrom(rgb, fps), fps, ppg_seragam, fs_acuan, args.jendela_s)
        for b in baris:
            b["subjek"] = nama
        semua += baris
        lap["per_subjek"][nama] = {
            **ringkas(baris),
            "status": "ok",
            **info,
            "persen_frame_tanpa_wajah": round(
                100.0 * float(np.isnan(rgb).any(axis=1).mean()), 2
            ),
            "detik_proses": round(time.perf_counter() - t0, 1),
        }
        print(nama, lap["per_subjek"][nama])
    per = [v for v in lap["per_subjek"].values() if v["n_jendela"]]
    lap["subjek_dilewati"] = {
        n: v["status"] for n, v in lap["per_subjek"].items() if v["status"] != "ok"
    }
    lap["gabungan_jendela"] = ringkas(semua)
    lap["antarsubjek"] = {
        "n_subjek": len(per),
        "median_mae_bpm": round(float(np.median([v["mae_bpm"] for v in per])), 2)
        if per
        else None,
        "rerata_mae_bpm": round(float(np.mean([v["mae_bpm"] for v in per])), 2)
        if per
        else None,
    }
    tulis_json(folder / "v3b_ringkasan.json", lap)
    with open(folder / "v3b_per_jendela.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=["subjek", "mulai_s", "hr_rppg", "hr_acuan", "galat"]
        )
        w.writeheader()
        w.writerows(semua)


if __name__ == "__main__":
    main()
