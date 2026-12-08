"""Grafik slide PNG 200 dpi dari hasil uji pendahuluan (tanpa data peserta atau citra wajah).

Istilah teknis di grafik ditulis dalam bahasa aslinya (fold, window, mean, loss, training,
test, padding, valence, arousal), tidak diterjemahkan.

1. ``01_kurva_latih_u4.png``: training loss, test loss, dan test CCC per epoch ST-GCN u4 (= b3)
   di AFEW-VA T90, mean 5 fold per seed, lalu mean dan sd antar-seed.
2. ``02_ablasi_3seed.png``: CCC valence dan arousal u2, u4, u6, mean dan sd antar-seed, dengan
   tabel jumlah parameter dan macro F1.
3. ``03_disfa_au.png``: ICC(3,1) dan MAE per AU untuk t90 dan t60 (konfigurasi sesi 17, satu seed),
   dengan MAE mean-guess (selalu menebak mean label training).
4. ``04_t45_vs_t90.png``: CCC valence dan arousal u2 dan u4 pada window T45 dan T90, 3 seed,
   fold aktor identik, beserta persen window berpadding.
5. ``05_disfa_sebelum_sesudah.png``: AU head t90 sebelum perbaikan dan sesudah perbaikan
   (normalisasi per subjek dan loss berbobot untuk intensitas > 0), mean dan sd antar-seed.

    python -m scripts.validasi.grafik_slide --runs D:/moodin_runs --keluaran D:/moodin_runs/grafik_slide

Sumber: ``ablasi_s16`` dan ``v2_b3_kurva`` (seed 42), ``ablasi_s17/seed43`` dan ``seed44``,
``t45_s18/seed<N>``, ``disfa/v7_au_t90*.json``, ``s18/padding_s18.json``. Grafik yang sumbernya
belum ada dilewati.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.validasi._umum import bawaan, pastikan_di_luar_repo, tulis_json

ARS = (("u2", "u2"), ("b3", "u4"), ("u6", "u6"))
AU = ("AU1", "AU4", "AU6", "AU12")


def folder_seed(runs: Path, seed: int, ars: str, T: int = 90) -> Path:
    if T == 45:
        return runs / "t45_s18" / f"seed{seed}"
    if seed == 42:
        return runs / ("v2_b3_kurva/T90" if ars == "b3" else "ablasi_s16")
    return runs / "ablasi_s17" / f"seed{seed}"


def angka(v: float, d: int = 3) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def baca_kurva(folder: Path, ars: str) -> np.ndarray | None:
    """(fold, epoch, 4): training loss, test loss, test CCC valence, test CCC arousal."""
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


def stat(v) -> dict:
    v = np.asarray(v, float)
    return {
        "rerata": round(float(v.mean()), 4),
        "sd": round(float(v.std(ddof=1)), 4) if len(v) > 1 else None,
    }


def ringkasan_ablasi(runs: Path, seeds, T: int = 90, ars_daftar=ARS) -> dict:
    hasil = {}
    for ars, label in ars_daftar:
        per_seed = []
        for sd in seeds:
            p = folder_seed(runs, sd, ars, T) / f"v2_T{T}_{ars}_ringkasan.json"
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
                    "padding": d.get("padding"),
                    "detik_latih": sum(
                        x.get("detik_latih", 0) for x in d.get("per_lipatan", [])
                    ),
                }
            )
        if not per_seed:
            continue
        hasil[label] = {
            "T": T,
            "n_seed": len(per_seed),
            "seed": [x["seed"] for x in per_seed],
            "parameter": per_seed[0]["parameter"],
            "padding": per_seed[0]["padding"],
            **{
                k: stat([x[k] for x in per_seed])
                for k in ("ccc_valensi", "ccc_arousal", "f1_makro", "detik_latih")
            },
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
    m = per_seed.mean(axis=0)
    s = per_seed.std(axis=0, ddof=1) if len(kurva) > 1 else np.zeros_like(per_seed[0])
    ep = np.arange(1, m.shape[0] + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, (nama, warna) in enumerate(
        (("training loss", "#1f77b4"), ("test loss", "#d62728"))
    ):
        ax[0].plot(ep, m[:, j], color=warna, label=nama)
        ax[0].fill_between(
            ep, m[:, j] - s[:, j], m[:, j] + s[:, j], color=warna, alpha=0.2
        )
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("loss (MSE + 1 - CCC)")
    ax[0].legend()
    for j, (nama, warna) in zip(
        (2, 3), (("CCC valence", "#2ca02c"), ("CCC arousal", "#9467bd"))
    ):
        ax[1].plot(ep, m[:, j], color=warna, label=nama)
        ax[1].fill_between(
            ep, m[:, j] - s[:, j], m[:, j] + s[:, j], color=warna, alpha=0.2
        )
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("test CCC")
    ax[1].legend()
    fig.suptitle(
        f"ST-GCN u4, AFEW-VA T90: mean 5 fold aktor, band = sd antar {len(kurva)} seed"
    )
    fig.tight_layout()
    fig.savefig(out / "01_kurva_latih_u4.png", dpi=200)
    plt.close(fig)
    return {"n_seed": len(kurva), "epoch_rugi_uji_minimum": int(ep[np.argmin(m[:, 1])])}


def _batang(ax, x, abl, label, lebar=0.35):
    for k, (kunci, warna, nama) in enumerate(
        (
            ("ccc_valensi", "#2ca02c", "CCC valence"),
            ("ccc_arousal", "#9467bd", "CCC arousal"),
        )
    ):
        ax.bar(
            x + (k - 0.5) * lebar,
            [abl[a][kunci]["rerata"] for a in label],
            lebar,
            yerr=[abl[a][kunci]["sd"] or 0 for a in label],
            capsize=4,
            color=warna,
            label=nama,
        )


def gambar_ablasi(abl: dict, out: Path, plt) -> None:
    label = list(abl)
    x = np.arange(len(label))
    fig, ax = plt.subplots(
        2, 1, figsize=(8, 6.4), gridspec_kw={"height_ratios": [2.2, 1]}
    )
    _batang(ax[0], x, abl, label)
    ax[0].set_xticks(x, label)
    ax[0].set_ylabel("CCC (mean 5 fold)")
    ax[0].legend()
    ax[0].set_title("bar = mean antar-seed, error bar = sd antar-seed")
    ax[1].axis("off")

    def rs(a: str, k: str) -> str:
        return f"{angka(abl[a][k]['rerata'])} ± {angka(abl[a][k]['sd'] or 0)}"

    # Waktu training tidak ditampilkan: run antar-seed berbagi GPU dengan pekerjaan lain.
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
            "Variant",
            "Parameter",
            "CCC valence",
            "CCC arousal",
            "Macro F1",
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
        "Ablasi jumlah unit ST-GCN, AFEW-VA T90, 5 fold aktor identik (mean ± sd antar-seed)"
    )
    fig.tight_layout()
    fig.savefig(out / "02_ablasi_3seed.png", dpi=200)
    plt.close(fig)


def _baca_au(p: Path) -> dict | None:
    return (
        json.loads(p.read_text(encoding="utf-8"))["gabungan_uji"]
        if p.exists()
        else None
    )


def gambar_disfa(runs: Path, out: Path, plt) -> dict | None:
    data = {
        v: d
        for v in ("t90", "t60")
        if (d := _baca_au(runs / "disfa" / f"v7_au_{v}.json"))
    }
    if not data:
        return None
    x = np.arange(len(AU))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (v, warna) in enumerate(zip(data, ("#1f77b4", "#ff7f0e"))):
        ax[0].bar(
            x + (k - 0.5) * 0.35,
            [data[v][a]["icc31"] for a in AU],
            0.35,
            color=warna,
            label=v,
        )
        ax[1].bar(
            x + (k - 0.5) * 0.35,
            [data[v][a]["mae"] for a in AU],
            0.35,
            color=warna,
            label=f"{v} model",
        )
    pembanding = data.get("t90") or next(iter(data.values()))
    ax[1].scatter(
        x,
        [pembanding[a]["mae_tebak_rerata_latih"] for a in AU],
        color="k",
        marker="_",
        s=300,
        label="mean-guess",
    )
    for a_ in ax:
        a_.set_xticks(x, AU)
        a_.legend(fontsize=8)
    ax[0].set_ylabel("ICC(3,1)")
    ax[1].set_ylabel("MAE (intensitas 0-5)")
    fig.suptitle(
        "AU head di atas ST-GCN, DISFA 27 subjek, 3 fold subjek (pooled test, satu seed)"
    )
    fig.tight_layout()
    fig.savefig(out / "03_disfa_au.png", dpi=200)
    plt.close(fig)
    return data


def padding_t(runs: Path, abl: dict, T: int) -> dict | None:
    """Statistik padding dari ringkasan run; bila tidak ada, dari s18/padding_s18.json."""
    for v in abl.values():
        if v.get("padding"):
            return v["padding"]
    p = runs / "s18" / "padding_s18.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get(f"T{T}")
    return None


def gambar_t45_t90(runs: Path, seeds, out: Path, plt) -> dict | None:
    pasangan = (("u2", "u2"), ("b3", "u4"))
    a90 = ringkasan_ablasi(runs, seeds, 90, pasangan)
    a45 = ringkasan_ablasi(runs, seeds, 45, pasangan)
    if not a45 or not a90:
        return None
    pad = {45: padding_t(runs, a45, 45), 90: padding_t(runs, a90, 90)}
    kombinasi = [
        (T, lab, a)
        for lab in ("u2", "u4")
        for T, a in ((45, a45), (90, a90))
        if lab in a
    ]
    label = [f"{lab}\nT{T}" for T, lab, _ in kombinasi]
    gab = {lb: a[lab] for lb, (T, lab, a) in zip(label, kombinasi)}
    x = np.arange(len(label))
    fig, ax = plt.subplots(
        2, 1, figsize=(8, 6.4), gridspec_kw={"height_ratios": [2.2, 1]}
    )
    _batang(ax[0], x, gab, label)
    ax[0].set_xticks(x, label)
    ax[0].set_ylabel("CCC (mean 5 fold)")
    ax[0].legend()
    ax[0].set_title("bar = mean antar-seed, error bar = sd antar-seed")
    ax[1].axis("off")
    sel = []
    for lb, (T, lab, a) in zip(label, kombinasi):
        p = pad[T] or {}
        sel.append(
            [
                lb.replace("\n", " "),
                f"{angka(gab[lb]['ccc_valensi']['rerata'])} ± {angka(gab[lb]['ccc_valensi']['sd'] or 0)}",
                f"{angka(gab[lb]['ccc_arousal']['rerata'])} ± {angka(gab[lb]['ccc_arousal']['sd'] or 0)}",
                str(p.get("n_window", "-")),
                f"{angka(p['persen_window_berpadding'], 1)}%" if p else "-",
                f"{angka(p['persen_frame_padding'], 1)}%" if p else "-",
                str(gab[lb]["n_seed"]),
            ]
        )
    t = ax[1].table(
        cellText=sel,
        colLabels=[
            "Variant",
            "CCC valence",
            "CCC arousal",
            "Window",
            "Window padded",
            "Frame padding",
            "Seed",
        ],
        colWidths=[0.12, 0.2, 0.2, 0.1, 0.15, 0.15, 0.08],
        loc="center",
        cellLoc="center",
    )
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    t.scale(1, 1.45)
    fig.suptitle(
        "AFEW-VA window T45 vs T90 (30 Hz), 5 fold aktor identik (mean ± sd antar-seed)"
    )
    fig.tight_layout()
    fig.savefig(out / "04_t45_vs_t90.png", dpi=200)
    plt.close(fig)
    return {"T45": a45, "T90": a90, "padding": pad}


def _kumpul_au(berkas: list[Path]) -> dict | None:
    isi = [d for p in berkas if (d := _baca_au(p))]
    if not isi:
        return None
    return {
        a: {
            m: stat([d[a][m] for d in isi])
            for m in ("icc31", "mae", "mae_tebak_rerata_latih")
        }
        | {"n_seed": len(isi)}
        for a in AU
    }


def gambar_disfa_sebelum_sesudah(runs: Path, seeds, out: Path, plt) -> dict | None:
    d = runs / "disfa"
    sebelum = _kumpul_au(
        [d / "v7_au_t90.json"]
        + [d / f"v7_au_t90_lama_s{s}.json" for s in seeds if s != 42]
    )
    sesudah = _kumpul_au([d / f"v7_au_t90_perbaikan_s{s}.json" for s in seeds])
    if not sebelum or not sesudah:
        return None
    # Diagnosis satu seed: hanya normalisasi per subjek, tanpa weighted loss (opsional).
    norm = _kumpul_au([d / "v7_au_t90_norm_s42.json"])
    seri = [
        (f"sebelum ({sebelum['AU1']['n_seed']} seed)", sebelum, "#9e9e9e"),
        *([(f"norm per subjek saja ({norm['AU1']['n_seed']} seed)", norm, "#8fbcd4")] if norm else []),
        (f"sesudah ({sesudah['AU1']['n_seed']} seed)", sesudah, "#1f77b4"),
    ]
    lebar = 0.8 / len(seri)
    x = np.arange(len(AU))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
    for k, (nama, r, warna) in enumerate(seri):
        for j, m in enumerate(("icc31", "mae")):
            ax[j].bar(
                x + (k - (len(seri) - 1) / 2) * lebar,
                [r[a][m]["rerata"] for a in AU],
                lebar,
                # satu seed: tanpa error bar (sd tidak terdefinisi), bukan sd = 0
                yerr=[r[a][m]["sd"] for a in AU] if r["AU1"]["n_seed"] > 1 else None,
                capsize=3,
                color=warna,
                label=nama,
            )
    ax[1].scatter(
        x,
        [sesudah[a]["mae_tebak_rerata_latih"]["rerata"] for a in AU],
        color="k",
        marker="_",
        s=300,
        label="mean-guess",
    )
    for a_ in ax:
        a_.set_xticks(x, AU)
        a_.legend(fontsize=8)
    ax[0].set_ylabel("ICC(3,1)")
    ax[1].set_ylabel("MAE (intensitas 0-5)")
    fig.suptitle(
        "DISFA AU head t90: sesudah = normalisasi per subjek + weighted loss intensitas > 0 (pooled test, mean ± sd antar-seed)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out / "05_disfa_sebelum_sesudah.png", dpi=200)
    plt.close(fig)
    return {"sebelum": sebelum, "norm_saja": norm, "sesudah": sesudah}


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
    lap["t45_vs_t90"] = gambar_t45_t90(runs, args.seed, out, plt)
    lap["disfa_sebelum_sesudah"] = gambar_disfa_sebelum_sesudah(
        runs, args.seed, out, plt
    )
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
