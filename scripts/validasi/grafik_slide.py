"""Grafik slide PNG 200 dpi dari hasil uji pendahuluan (tanpa data peserta atau citra wajah).

1. ``01_kurva_latih_u4.png``: rugi dan CCC uji per epoch ST-GCN u4 (= b3) di AFEW-VA T90, rerata
   5 lipatan per seed, lalu rerata dan sd antarseed.
2. ``02_ablasi_3seed.png``: CCC valensi dan arousal u2, u4, u6, rerata dan sd antarseed, dengan
   tabel parameter, F1 makro, dan waktu latih.
3. ``03_disfa_au.png``: ICC(3,1) dan MAE per AU untuk varian t90 dan t60, dengan MAE pembanding
   yang selalu menebak rerata latih.

    python -m scripts.validasi.grafik_slide --runs D:/moodin_runs --keluaran D:/moodin_runs/grafik_slide

Sumber: ``ablasi_s16`` dan ``v2_b3_kurva`` (seed 42), ``ablasi_s17/seed43`` dan ``seed44``,
``disfa/v7_au_t90.json`` dan ``v7_au_t60.json``. Grafik yang sumbernya belum ada dilewati.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.validasi._umum import bawaan, pastikan_di_luar_repo, tulis_json

ARS = (("u2", "u2"), ("b3", "u4"), ("u6", "u6"))


def folder_seed(runs: Path, seed: int, ars: str) -> Path:
    if seed == 42:
        return runs / ("v2_b3_kurva/T90" if ars == "b3" else "ablasi_s16")
    return runs / "ablasi_s17" / f"seed{seed}"


def baca_kurva(folder: Path, ars: str) -> np.ndarray | None:
    """(lipatan, epoch, 4): rugi_latih, rugi_uji, ccc_valensi_uji, ccc_arousal_uji."""
    berkas = sorted(folder.glob(f"kurva_T90_{ars}_lipatan*.csv"))
    if not berkas:
        return None
    data = []
    for b in berkas:
        with open(b, encoding="utf-8") as f:
            baris = list(csv.DictReader(f))
        data.append(
            [
                [
                    float(r[k])
                    for k in (
                        "rugi_latih",
                        "rugi_uji",
                        "ccc_valensi_uji",
                        "ccc_arousal_uji",
                    )
                ]
                for r in baris
            ]
        )
    return np.array(data)


def ringkasan_ablasi(runs: Path, seeds) -> dict:
    hasil = {}
    for ars, label in ARS:
        per_seed = []
        for sd in seeds:
            p = folder_seed(runs, sd, ars) / f"v2_T90_{ars}_ringkasan.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            r = d["ringkasan"]
            per_seed.append(
                {
                    "seed": sd,
                    "ccc_valensi": r["ccc_valensi"]["rerata"],
                    "ccc_arousal": r["ccc_arousal"]["rerata"],
                    "f1_makro": r["f1_makro"]["rerata"],
                    "parameter": d.get("parameter"),
                    "detik_latih": sum(
                        x.get("detik_latih", 0) for x in d.get("per_lipatan", [])
                    ),
                }
            )
        if not per_seed:
            continue

        def stat(k):
            v = np.array([x[k] for x in per_seed], float)
            return {
                "rerata": round(float(v.mean()), 4),
                "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
            }

        hasil[label] = {
            "n_seed": len(per_seed),
            "seed": [x["seed"] for x in per_seed],
            "parameter": per_seed[0]["parameter"],
            "ccc_valensi": stat("ccc_valensi"),
            "ccc_arousal": stat("ccc_arousal"),
            "f1_makro": stat("f1_makro"),
            "detik_latih": stat("detik_latih"),
            "per_seed": per_seed,
        }
    return hasil


def gambar_kurva(runs: Path, seeds, out: Path, plt) -> dict | None:
    kurva = [
        k
        for sd in seeds
        if (k := baca_kurva(folder_seed(runs, sd, "b3"), "b3")) is not None
    ]
    if not kurva:
        return None
    per_seed = np.stack([k.mean(axis=0) for k in kurva])  # (seed, epoch, 4)
    m, s = (
        per_seed.mean(axis=0),
        per_seed.std(axis=0, ddof=1) if len(kurva) > 1 else np.zeros_like(per_seed[0]),
    )
    ep = np.arange(1, m.shape[0] + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, (nama, warna) in enumerate(
        (("rugi latih", "#1f77b4"), ("rugi uji", "#d62728"))
    ):
        ax[0].plot(ep, m[:, j], color=warna, label=nama)
        ax[0].fill_between(
            ep, m[:, j] - s[:, j], m[:, j] + s[:, j], color=warna, alpha=0.2
        )
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("rugi (MSE)")
    ax[0].legend()
    for j, (nama, warna) in zip(
        (2, 3), (("CCC valensi", "#2ca02c"), ("CCC arousal", "#9467bd"))
    ):
        ax[1].plot(ep, m[:, j], color=warna, label=nama)
        ax[1].fill_between(
            ep, m[:, j] - s[:, j], m[:, j] + s[:, j], color=warna, alpha=0.2
        )
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("CCC data uji")
    ax[1].legend()
    fig.suptitle(
        f"ST-GCN u4, AFEW-VA T90: rerata 5 lipatan aktor, pita = sd antar {len(kurva)} seed"
    )
    fig.tight_layout()
    fig.savefig(out / "01_kurva_latih_u4.png", dpi=200)
    plt.close(fig)
    return {"n_seed": len(kurva), "epoch_rugi_uji_minimum": int(ep[np.argmin(m[:, 1])])}


def gambar_ablasi(abl: dict, out: Path, plt) -> None:
    label = list(abl)
    x = np.arange(len(label))
    fig, ax = plt.subplots(
        2, 1, figsize=(8, 6.4), gridspec_kw={"height_ratios": [2.2, 1]}
    )
    for k, (kunci, warna) in enumerate(
        (("ccc_valensi", "#2ca02c"), ("ccc_arousal", "#9467bd"))
    ):
        mean = [abl[a][kunci]["rerata"] for a in label]
        sd = [abl[a][kunci]["sd"] or 0 for a in label]
        ax[0].bar(
            x + (k - 0.5) * 0.35,
            mean,
            0.35,
            yerr=sd,
            capsize=4,
            color=warna,
            label=kunci.replace("ccc_", "CCC "),
        )
    ax[0].set_xticks(x, label)
    ax[0].set_ylabel("CCC (rerata 5 lipatan)")
    ax[0].legend()
    ax[0].set_title("Batang = rerata antarseed, garis = sd antarseed")
    ax[1].axis("off")

    def angka(v: float) -> str:
        return f"{v:.3f}".replace(".", ",")

    def rs(a: str, k: str) -> str:
        return f"{angka(abl[a][k]['rerata'])} ± {angka(abl[a][k]['sd'] or 0)}"

    # Waktu latih tidak ditampilkan: run antarseed berbagi GPU dengan pekerjaan lain, jadi tidak sebanding.
    sel = [
        [
            a,
            f"{abl[a]['parameter']:,}".replace(",", "."),
            rs(a, "ccc_valensi"),
            rs(a, "ccc_arousal"),
            rs(a, "f1_makro"),
            str(abl[a]["n_seed"]),
        ]
        for a in label
    ]
    t = ax[1].table(
        cellText=sel,
        colLabels=[
            "Varian",
            "Parameter",
            "CCC valensi",
            "CCC arousal",
            "F1 makro",
            "Seed",
        ],
        colWidths=[0.1, 0.16, 0.22, 0.22, 0.22, 0.08],
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 1.5)
    fig.suptitle(
        "Ablasi jumlah unit ST-GCN, AFEW-VA T90, 5 lipatan aktor identik (rerata ± sd antarseed)"
    )
    fig.tight_layout()
    fig.savefig(out / "02_ablasi_3seed.png", dpi=200)
    plt.close(fig)


def gambar_disfa(runs: Path, out: Path, plt) -> dict | None:
    data = {}
    for v in ("t90", "t60"):
        p = runs / "disfa" / f"v7_au_{v}.json"
        if p.exists():
            data[v] = json.loads(p.read_text(encoding="utf-8"))["gabungan_uji"]
    if not data:
        return None
    au = list(next(iter(data.values())))
    x = np.arange(len(au))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (v, warna) in enumerate(zip(data, ("#1f77b4", "#ff7f0e"))):
        ax[0].bar(
            x + (k - 0.5) * 0.35,
            [data[v][a]["icc31"] for a in au],
            0.35,
            color=warna,
            label=v,
        )
        ax[1].bar(
            x + (k - 0.5) * 0.35,
            [data[v][a]["mae"] for a in au],
            0.35,
            color=warna,
            label=f"{v} model",
        )
    pembanding = data.get("t90") or next(iter(data.values()))
    ax[1].scatter(
        x,
        [pembanding[a]["mae_tebak_rerata_latih"] for a in au],
        color="k",
        marker="_",
        s=300,
        label="tebak rerata latih",
    )
    for a_ in ax:
        a_.set_xticks(x, au)
        a_.legend(fontsize=8)
    ax[0].set_ylabel("ICC(3,1)")
    ax[1].set_ylabel("MAE (skala 0 sampai 5)")
    fig.suptitle(
        "Kepala AU di atas ST-GCN, DISFA 27 subjek, 3 lipatan subjek (gabungan uji, satu seed)"
    )
    fig.tight_layout()
    fig.savefig(out / "03_disfa_au.png", dpi=200)
    plt.close(fig)
    return data


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--runs", default=bawaan("runs"))
    ap.add_argument("--keluaran", default=bawaan("runs", "grafik_slide"))
    ap.add_argument("--seed", type=int, nargs="+", default=[42, 43, 44])
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = Path(args.runs)
    out = pastikan_di_luar_repo(args.keluaran)
    abl = ringkasan_ablasi(runs, args.seed)
    lap = {"ablasi": abl, "kurva": gambar_kurva(runs, args.seed, out, plt)}
    if abl:
        gambar_ablasi(abl, out, plt)
    lap["disfa"] = gambar_disfa(runs, out, plt) is not None
    tulis_json(out / "grafik_slide.json", lap)
    print(
        json.dumps(
            {
                k: (v["ccc_valensi"], v["ccc_arousal"], v["n_seed"])
                for k, v in abl.items()
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
