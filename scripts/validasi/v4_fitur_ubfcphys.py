"""V4 tahap fitur: tabel fitur HRV per jendela untuk subjek UBFC-Phys terpilih, beserta alasan penolakan.

Sumber sinyal pulsa:
  * ``bvp``  BVP kontak 64 Hz, batas atas (tanpa galat rPPG);
  * ``rppg`` sinyal CHROM dari ``rppg/sN_Tk.npz`` hasil ``v4_unduh_ubfcphys video``.

Panjang jendela, fitur, ``min_lf_s``, dan ``fs_puncak`` dibaca dari models/stress/config.yaml
(KK-JENDELA dan KK-HRV belum diputuskan, jadi semua panjang di config dihitung). Jendela
digeser setengah panjangnya.

Baseline (``--baseline t1_awal``): fitur dari T1 detik 0 sampai ``baseline.durasi_s`` (bawaan
90 s). Jendela Normal hanya diambil dari sisa T1 sesudah segmen itu, jadi tidak ada jendela yang
ikut membentuk baseline-nya sendiri. Kolom ``<fitur>_d`` = fitur - baseline; fitur frekuensi
baseline hanya ada bila durasi baseline >= min_lf_s. Dengan T1 180 s dan baseline 90 s, sisa T1
cukup untuk dua jendela 60 s, satu jendela 90 s, dan nol jendela 120 s.

``--banding-interpolasi`` menjalankan tiap konfigurasi dua kali (puncak pada 64 Hz asli dan
sesudah interpolasi kubik ke fs_puncak) agar jumlah jendela valid bisa dibandingkan.

``--banding-jarak 0.6`` menambah varian dengan jarak minimum antarpuncak 0,6 kali periode HR
dominan jendela (``hrv.jarak_relatif_hr``), tanpa mengubah config. Berkas varian itu berakhiran
``_jarak0.6``. ``--cek-harmonik`` menambah satu varian lagi di atasnya (``hrv.cek_harmonik``,
berakhiran ``_jarak0.6_harmonik``): f0/2 dipakai hanya bila harmonik ketiganya ada.
``--panjang 60 90`` membatasi panjang jendela yang dihitung; bawaan semua panjang di config.

    python -m scripts.validasi.v4_fitur_ubfcphys --banding-interpolasi
    python -m scripts.validasi.v4_fitur_ubfcphys --banding-jarak 0.6
    python -m scripts.validasi.v4_fitur_ubfcphys --banding-jarak 0.6 --cek-harmonik --panjang 60 90 --keluaran D:/moodin_runs/v4_s15

Keluaran di <runs>/v4: CSV per konfigurasi dan v4_fitur_ringkasan.json (jumlah valid dan alasan
penolakan per kelas dan per subjek).
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from data.loaders.ubfc_phys import (
    FS_BVP,
    KELAS_STRES,
    TUGAS,
    baca_bvp,
    jendela,
    label_tugas,
)
from models.stress.hrv import (
    ALASAN,
    analisis_jendela,
    baca_config,
    fitur_config,
    setelan_untuk,
)
from scripts.validasi._umum import (
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    periksa_isi,
    tulis_json,
)

KOLOM_AWAL = (
    "subjek",
    "kelompok",
    "tugas",
    "label",
    "mulai_s",
    "panjang_s",
    "valid",
    "alasan",
)


def sinyal_subjek(
    akar: Path, sid: str, sumber: str
) -> dict[str, tuple[np.ndarray, float]]:
    out = {}
    for t in TUGAS:
        if sumber == "bvp":
            out[t] = (baca_bvp(akar / "sinyal" / sid / f"bvp_{sid}_{t}.csv"), FS_BVP)
        else:
            p = akar / "rppg" / f"{sid}_{t}.npz"
            if not p.exists():
                raise FileNotFoundError(f"{p} belum ada; jalankan tahap video dulu.")
            z = np.load(p)
            out[t] = (z["rppg"].astype(np.float64), float(z["fps"]))
    return out


def fitur_baseline(sinyal, baseline_s: float, cfg: dict, **ganti) -> dict | None:
    x, fs = sinyal["T1"]
    return analisis_jendela(
        x[: int(round(baseline_s * fs))], fs, setelan_untuk(baseline_s, cfg, **ganti)
    ).fitur


def baris_subjek(
    sid, kelompok, sinyal, panjang_s, cfg, baseline, baseline_s, **ganti
) -> list[dict]:
    setelan = setelan_untuk(panjang_s, cfg, **ganti)
    dasar = (
        fitur_baseline(sinyal, baseline_s, cfg, **ganti)
        if baseline == "t1_awal"
        else None
    )
    out = []
    for t in TUGAS:
        x, fs = sinyal[t]
        mulai = baseline_s if (baseline == "t1_awal" and t == "T1") else 0.0
        for a, b in jendela(len(x), fs, panjang_s, panjang_s / 2, mulai):
            h = analisis_jendela(x[a:b], fs, setelan)
            r = {
                "subjek": sid,
                "kelompok": kelompok,
                "tugas": t,
                "label": label_tugas(t, kelompok),
                "mulai_s": round(a / fs, 2),
                "panjang_s": panjang_s,
                "valid": h.valid,
                "alasan": h.alasan or "",
                "n_puncak": h.n_puncak,
                "n_ibi_awal": h.n_ibi_awal,
                "n_luar_rentang": h.n_luar_rentang,
                "n_artefak": h.n_artefak,
            }
            if h.valid:
                r.update({k: h.fitur[k] for k in setelan.fitur})
                r.update(
                    n_ibi=h.fitur["n_ibi"],
                    proporsi_ibi_valid=round(h.fitur["proporsi_ibi_valid"], 3),
                )
                if baseline == "t1_awal":
                    for k in setelan.fitur:
                        ada = dasar is not None and k in dasar
                        r[f"{k}_d"] = h.fitur[k] - dasar[k] if ada else float("nan")
            out.append(r)
    return out


def ringkas_penolakan(semua: list[dict]) -> dict:
    """Jumlah jendela, valid, dan alasan penolakan per kelas dan per subjek."""

    def satu(baris):
        alasan = Counter(r["alasan"] for r in baris if not r["valid"])
        return {
            "jendela": len(baris),
            "valid": sum(r["valid"] for r in baris),
            "alasan": {a: alasan[a] for a in ALASAN if alasan[a]},
        }

    per_kelas = {
        KELAS_STRES[k]: satu([r for r in semua if r["label"] == k])
        for k in range(len(KELAS_STRES))
    }
    per_subjek = {
        s: satu([r for r in semua if r["subjek"] == s])
        for s in dict.fromkeys(r["subjek"] for r in semua)
    }
    return {"total": satu(semua), "per_kelas": per_kelas, "per_subjek": per_subjek}


def tulis_csv(path: Path, baris: list[dict]) -> None:
    kolom = list(KOLOM_AWAL) + sorted({k for r in baris for k in r} - set(KOLOM_AWAL))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(baris)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--akar", default=bawaan("runs", "ubfc_phys"))
    ap.add_argument("--keluaran", default=bawaan("runs", "v4"))
    ap.add_argument("--config", help="bawaan models/stress/config.yaml")
    ap.add_argument("--sumber", nargs="+", default=["bvp"], choices=("bvp", "rppg"))
    ap.add_argument("--baseline", choices=("tanpa", "t1_awal"), default="t1_awal")
    ap.add_argument("--banding-interpolasi", action="store_true")
    ap.add_argument(
        "--banding-jarak",
        type=float,
        metavar="R",
        help="tambah varian jarak puncak R x periode HR (mis. 0.6)",
    )
    ap.add_argument(
        "--cek-harmonik",
        action="store_true",
        help="bersama --banding-jarak: tambah varian dengan cek harmonik ketiga",
    )
    ap.add_argument("--panjang", type=float, nargs="+", help="panjang jendela (s); bawaan dari config")
    args = ap.parse_args()
    periksa_isi(args, "akar", "keluaran")
    if args.cek_harmonik and args.banding_jarak is None:
        ap.error("--cek-harmonik hanya berlaku bersama --banding-jarak")

    cfg = baca_config(args.config)
    baseline_s = float(cfg["baseline"]["durasi_s"])
    akar = Path(args.akar)
    folder = pastikan_di_luar_repo(args.keluaran)
    pil = json.loads((akar / "pilihan.json").read_text(encoding="utf-8"))["pilihan"]
    varian = (
        [("asli", {"fs_puncak": None}), (f"{int(cfg['hrv']['fs_puncak'])}hz", {})]
        if args.banding_interpolasi
        else [
            (
                f"{int(cfg['hrv']['fs_puncak'])}hz"
                if cfg["hrv"].get("fs_puncak")
                else "asli",
                {},
            )
        ]
    )
    if args.banding_jarak is not None:
        varian += [
            (f"{n}_jarak{args.banding_jarak:g}", {**g, "jarak_relatif_hr": args.banding_jarak})
            for n, g in varian
        ]
        if args.cek_harmonik:
            varian += [
                (f"{n}_harmonik", {**g, "cek_harmonik": True})
                for n, g in varian
                if "jarak_relatif_hr" in g
            ]
    lap = {
        "lingkungan": info_lingkungan(),
        "subjek": pil,
        "baseline": args.baseline,
        "baseline_s": baseline_s,
        "min_lf_s": cfg["hrv"]["min_lf_s"],
        "fitur_config": list(fitur_config(cfg["hrv"])),
        "pemetaan_kelas": "ASUMSI: T1 Normal; T2/T3 ctrl Stres Ringan; T2/T3 test Stres Akut",
        "tabel": {},
    }
    cache = {sid: {s: sinyal_subjek(akar, sid, s) for s in args.sumber} for sid in pil}
    for sumber in args.sumber:
        for panjang in args.panjang or cfg["hrv"]["jendela_s"]:
            panjang = float(panjang)
            for nama_v, ganti in varian:
                semua = []
                for sid, kel in pil.items():
                    semua += baris_subjek(
                        sid,
                        kel,
                        cache[sid][sumber],
                        panjang,
                        cfg,
                        args.baseline,
                        baseline_s,
                        **ganti,
                    )
                nama = f"fitur_{sumber}_{int(panjang)}s_{args.baseline}_{nama_v}.csv"
                tulis_csv(folder / nama, semua)
                r = ringkas_penolakan(semua)
                r["fitur"] = list(setelan_untuk(panjang, cfg, **ganti).fitur)
                lap["tabel"][nama] = r
                print(
                    nama,
                    {k: (v["valid"], v["jendela"]) for k, v in r["per_kelas"].items()},
                    r["total"]["alasan"],
                )
                kosong = [k for k, v in r["per_kelas"].items() if v["valid"] == 0]
                if kosong:
                    print(
                        f"  Kelas tanpa jendela valid: {kosong}. Tiga kelas tidak bisa dinilai pada konfigurasi ini."
                    )
    tulis_json(folder / "v4_fitur_ringkasan.json", lap)


if __name__ == "__main__":
    main()
