"""Diagnosa opsi jarak puncak (``jarak_relatif_hr``) per jendela V4: kenapa jendela ditolak.

Untuk setiap jendela yang lolos atau ditolak dengan alasan berbeda saat opsi dinyalakan, skrip
ini mencatat frekuensi dominan Welch tanpa aturan subharmonik, frekuensi yang dipilih
``frekuensi_dominan``, HR dari median IBI deteksi bawaan (jarak 1/4 detik) sebagai acuan, jarak
minimum yang dipakai opsi, serta median dan maksimum IBI pada kedua deteksi. Bawaan config tidak
diubah; opsi hanya dinyalakan di dalam skrip.

    python -m scripts.validasi.v4_diagnosa_jarak --jarak 0.6 --jendela 60 ^
        --keluaran D:/moodin_runs/v4_diagnosa
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from data.loaders.ubfc_phys import TUGAS, jendela
from models.stc_rppg.constants import HR_BAND_HZ
from models.stress.hrv import (
    PITA_F0,
    analisis_jendela,
    baca_config,
    deteksi_puncak,
    filter_pulsa,
    frekuensi_dominan,
    setelan_untuk,
)
from scripts.validasi._umum import (
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    periksa_isi,
    tulis_json,
)
from scripts.validasi.v4_fitur_ubfcphys import sinyal_subjek


def welch_argmax(y: np.ndarray, fs: float) -> float | None:
    from scipy.signal import welch

    n = min(y.size, int(16 * fs))
    if n < int(4 * fs):
        return None
    f, p = welch(y, fs=fs, nperseg=n)
    m = (f >= PITA_F0[0]) & (f <= PITA_F0[1])
    return float(f[m][np.argmax(p[m])]) if m.any() else None


def _ibi_ms(tp: np.ndarray) -> np.ndarray:
    return np.diff(tp) * 1000.0


def diagnosa(x: np.ndarray, fs: float, s_mati, s_nyala) -> dict:
    y = filter_pulsa(x, fs)
    f_argmax = welch_argmax(y, fs)
    f_pilih = frekuensi_dominan(y, fs)
    h0, h1 = analisis_jendela(x, fs, s_mati), analisis_jendela(x, fs, s_nyala)
    tp0, _ = deteksi_puncak(x, fs, s_mati)
    tp1, _ = deteksi_puncak(x, fs, s_nyala)
    i0, i1 = _ibi_ms(tp0), _ibi_ms(tp1)
    r = {
        "f0_welch_hz": None if f_argmax is None else round(f_argmax, 3),
        "f0_pilih_hz": None if f_pilih is None else round(f_pilih, 3),
        "subharmonik_dipakai": bool(
            f_argmax and f_pilih and abs(f_pilih - f_argmax / 2) < 1e-9
        ),
        "hr_acuan_bpm": round(60000.0 / float(np.median(i0)), 1) if i0.size else None,
        "jarak_opsi_s": None
        if not f_pilih
        else round(max(1.0 / HR_BAND_HZ[1], s_nyala.jarak_relatif_hr / f_pilih), 3),
        "alasan_mati": h0.alasan or "valid",
        "alasan_nyala": h1.alasan or "valid",
        "n_puncak_mati": h0.n_puncak,
        "n_puncak_nyala": h1.n_puncak,
        "ibi_median_mati_ms": round(float(np.median(i0)), 1) if i0.size else None,
        "ibi_median_nyala_ms": round(float(np.median(i1)), 1) if i1.size else None,
        "ibi_maks_nyala_ms": round(float(i1.max()), 1) if i1.size else None,
        "n_luar_rentang_nyala": h1.n_luar_rentang,
    }
    return r


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--akar", default=bawaan("runs", "ubfc_phys"))
    ap.add_argument("--keluaran", default=bawaan("runs", "v4_diagnosa"))
    ap.add_argument("--jarak", type=float, default=0.6)
    ap.add_argument("--jendela", type=float, default=60.0)
    args = ap.parse_args()
    periksa_isi(args, "akar", "keluaran")
    cfg = baca_config()
    baseline_s = float(cfg["baseline"]["durasi_s"])
    akar = Path(args.akar)
    pil = json.loads((akar / "pilihan.json").read_text(encoding="utf-8"))["pilihan"]
    s_mati = setelan_untuk(args.jendela, cfg)
    s_nyala = setelan_untuk(args.jendela, cfg, jarak_relatif_hr=args.jarak)
    baris = []
    for sid in pil:
        sinyal = sinyal_subjek(akar, sid, "bvp")
        for t in TUGAS:
            x, fs = sinyal[t]
            mulai = baseline_s if t == "T1" else 0.0
            for a, b in jendela(len(x), fs, args.jendela, args.jendela / 2, mulai):
                r = {"subjek": sid, "tugas": t, "mulai_s": round(a / fs, 1)}
                r.update(diagnosa(x[a:b], fs, s_mati, s_nyala))
                baris.append(r)
    folder = pastikan_di_luar_repo(args.keluaran)
    with open(
        folder / f"diagnosa_jarak{args.jarak:g}_{int(args.jendela)}s.csv",
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(baris[0]))
        w.writeheader()
        w.writerows(baris)
    baru = [r for r in baris if r["alasan_nyala"] == "ibi_di_luar_rentang"]
    lap = {
        "lingkungan": info_lingkungan(),
        "jarak_relatif_hr": args.jarak,
        "jendela_s": args.jendela,
        "n_jendela": len(baris),
        "n_ibi_di_luar_rentang_nyala": len(baru),
        "dari_jumlah_itu_subharmonik_dipakai": sum(
            r["subharmonik_dipakai"] for r in baru
        ),
        "dari_jumlah_itu_f0_pilih_di_bawah_setengah_hr_acuan": sum(
            1
            for r in baru
            if r["f0_pilih_hz"]
            and r["hr_acuan_bpm"]
            and r["f0_pilih_hz"] * 60 < 0.75 * r["hr_acuan_bpm"]
        ),
        "contoh": baru[:10],
    }
    tulis_json(folder / f"diagnosa_jarak{args.jarak:g}_{int(args.jendela)}s.json", lap)
    print(
        json.dumps({k: v for k, v in lap.items() if k not in ("contoh", "lingkungan")})
    )
    for r in baru[:5]:
        print(r)


if __name__ == "__main__":
    main()
