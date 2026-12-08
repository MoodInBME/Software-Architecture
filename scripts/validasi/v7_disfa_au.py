"""V7 DISFA, tahap c dan d: jendela 3 detik dan kepala AU di atas backbone ST-GCN.

Masukan: landmark 68 titik hasil ``v7_disfa_landmark`` (640 x 480, 20 fps, NaN bila gagal) dan
label intensitas AU DISFA (0..5) untuk AU1, AU4, AU6, AU12.

Jendela didefinisikan dalam detik: 3 detik, geser 0,5 detik, sehingga kedua varian memakai
rentang waktu yang sama persis.
  * ``t90`` (utama): trajektori koordinat landmark diinterpolasi linear dari 20 Hz ke 30 Hz
    (90 titik waktu). Label AU per titik waktu diambil dari frame 20 Hz terdekat (tidak
    diinterpolasi, karena ordinal), lalu dirata-rata per jendela.
  * ``t60`` (pembanding): 60 frame 20 Hz apa adanya, label rerata 60 frame.
Jendela dipakai hanya bila seluruh 61 frame sumber (3 detik ditambah titik ujung interpolasi)
punya landmark; frame gagal tidak diisi. Landmark dinormalisasi per frame seperti saat
inferensi (pusat centroid, dibagi jarak sudut mata luar).

Pelatihan: ST-GCN konfigurasi repo (4 unit, tanpa Transformer) dengan kepala AU (sigmoid, target
intensitas / 5), rugi MSE, Adam, pembagian per subjek 3 lipatan (``k_fold_subjects``, seed 42).
Metrik per AU pada skala 0..5: ICC(3,1) dan MAE, dihitung pada gabungan prediksi uji ketiga
lipatan, ditambah rerata dan sd per lipatan, dan MAE pembanding yang selalu menebak rerata latih.

    python -m scripts.validasi.v7_disfa_au --varian t90 t60

Perbaikan sesi 18 (opsional, bawaan mati sehingga run lama tetap bisa diulang):
  * ``--norm-subjek``: koordinat landmark tiap subjek dikurangi rerata koordinat subjek itu
    (rerata atas semua window dan frame, per titik dan sumbu). Hanya memakai masukan, tanpa
    label, sama seperti baseline personal di cermin. Untuk subjek uji, rerata dihitung dari
    window subjek uji itu sendiri (transduktif, tanpa label).
  * ``--bobot-nonnol``: rugi MSE berbobot. Untuk tiap AU, window berlabel > 0 diberi bobot
    n_nol / n_nonnol dari data training fold itu (dibatasi 1 sampai 10).
  * ``--seed`` hanya mengatur inisialisasi dan urutan training; pembagian fold subjek diatur
    ``--seed-lipatan`` (bawaan 42), sehingga 3 seed memakai fold yang sama.
  * ``--sufiks`` menambah akhiran nama berkas keluaran, misalnya ``_perbaikan_s43``.

    python -m scripts.validasi.v7_disfa_au --varian t90 --norm-subjek --bobot-nonnol --seed 43 --sufiks _perbaikan_s43

Keluaran di ``<runs>/disfa``: ``v7_au_<varian>.json`` dan ``v7_au_<varian>_prediksi.npz``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from scripts.validasi._umum import (
    REPO,
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    periksa_isi,
    tulis_json,
)

AU = (1, 4, 6, 12)
FPS_SUMBER = 20.0
FPS_TUJUAN = 30.0
DURASI_S = 3.0


def label_subjek(disfa: Path, sid: str) -> np.ndarray:
    """(F, 4) intensitas 0..5 untuk AU1, AU4, AU6, AU12."""
    from data.loaders.disfa import read_au_file

    kol = [
        read_au_file(str(disfa / "ActionUnit_Labels" / sid / f"{sid}_au{a}.txt"))
        for a in AU
    ]
    n = min(len(k) for k in kol)
    return np.stack([k[:n] for k in kol], axis=1)


def jendela_subjek(lm: np.ndarray, au: np.ndarray, geser_s: float) -> tuple[dict, dict]:
    """Return (data per varian, hitungan). lm (F, 68, 2) NaN bila gagal; au (F, 4)."""
    from data.preprocessing.affect_windows import normalize_landmarks_seq

    n_src = int(round(DURASI_S * FPS_SUMBER))  # 60
    n_dst = int(round(DURASI_S * FPS_TUJUAN))  # 90
    langkah = int(round(geser_s * FPS_SUMBER))
    F = min(len(lm), len(au))
    valid = ~np.isnan(lm[:F]).any(axis=(1, 2))
    t_src = np.arange(n_src + 1) / FPS_SUMBER
    t_dst = np.arange(n_dst) / FPS_TUJUAN
    idx_nn = np.rint(t_dst * FPS_SUMBER).astype(int)
    out = {"t90": ([], []), "t60": ([], [])}
    n_total = n_buang = 0
    for s in range(0, F - (n_src + 1) + 1, langkah):
        n_total += 1
        if not valid[s : s + n_src + 1].all():
            n_buang += 1
            continue
        seg = lm[s : s + n_src + 1].astype(np.float64)
        datar = seg.reshape(n_src + 1, -1)
        interp = np.stack(
            [np.interp(t_dst, t_src, datar[:, j]) for j in range(datar.shape[1])],
            axis=1,
        )
        x90 = normalize_landmarks_seq(interp.reshape(n_dst, 68, 2))
        x60 = normalize_landmarks_seq(seg[:n_src])
        out["t90"][0].append(x90.transpose(2, 0, 1))
        out["t90"][1].append(au[s + idx_nn].mean(axis=0))
        out["t60"][0].append(x60.transpose(2, 0, 1))
        out["t60"][1].append(au[s : s + n_src].mean(axis=0))
    data = {
        k: (np.stack(v[0]).astype(np.float32), np.stack(v[1]).astype(np.float32))
        if v[0]
        else None
        for k, v in out.items()
    }
    return data, {"jendela_total": n_total, "jendela_dibuang_frame_gagal": n_buang}


def buat_model(device):
    import yaml

    from models.st_gcn_graph_tran.train import build_model

    cfg = yaml.safe_load(
        (REPO / "models/st_gcn_graph_tran/config.yaml").read_text(encoding="utf-8")
    )
    cfg["model"]["head_type"] = "au_va"
    cfg["model"]["au_list"] = list(AU)
    return build_model(cfg).to(device), cfg


def norm_subjek(x: np.ndarray) -> np.ndarray:
    """x (N, 2, T, 68): kurangi rerata subjek per sumbu dan titik (atas window dan frame)."""
    return (x - x.mean(axis=(0, 2), keepdims=True)).astype(np.float32)


def bobot_nonnol(ytr: np.ndarray, batas: float = 10.0) -> np.ndarray:
    """Bobot per AU untuk window berlabel > 0: n_nol / n_nonnol, dibatasi 1..batas."""
    nonnol = ytr > 0
    n1 = nonnol.sum(axis=0)
    n0 = len(ytr) - n1
    w = np.where(n1 > 0, n0 / np.maximum(n1, 1), 1.0)  # AU tanpa label > 0: bobot 1
    return np.clip(w, 1.0, batas).astype(np.float32)


def latih_uji(xtr, ytr, xte, args, seed: int, device) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model, cfg = buat_model(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    xt = torch.from_numpy(xtr).to(device)
    yt = torch.from_numpy(ytr / 5.0).to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    pakai_bobot = bool(getattr(args, "bobot_nonnol", False))
    w_au = bobot_nonnol(ytr) if pakai_bobot else np.ones(ytr.shape[1], np.float32)
    w_t = torch.from_numpy(w_au).to(device)
    rugi_akhir = None
    for _ep in range(args.epoch):
        model.train()
        urut = torch.randperm(len(xt), generator=g)
        total = 0.0
        for i in range(0, len(xt), args.batch):
            b = urut[i : i + args.batch].to(device)
            pred = model(xt[b])["au"]
            if pakai_bobot:
                w = 1.0 + (w_t - 1.0) * (yt[b] > 0).float()
                rugi = (w * (pred - yt[b]) ** 2).sum() / w.sum()
            else:
                rugi = torch.nn.functional.mse_loss(pred, yt[b])
            opt.zero_grad()
            rugi.backward()
            opt.step()
            total += float(rugi) * len(b)
        rugi_akhir = total / len(xt)
    model.eval()
    with torch.no_grad():
        p = torch.cat(
            [
                model(torch.from_numpy(xte[i : i + 256]).to(device))["au"].cpu()
                for i in range(0, len(xte), 256)
            ]
        ).numpy()
    info = {
        "parameter": sum(q.numel() for q in model.parameters()),
        "rugi_latih_epoch_akhir": round(rugi_akhir, 5),
        "bobot_nonnol_per_au": [round(float(w), 3) for w in w_au] if pakai_bobot else None,
        "arsitektur": f"channels {cfg['model']['channels']}, transformer {cfg['model']['use_transformer']}",
    }
    return p * 5.0, info


def metrik(y: np.ndarray, p: np.ndarray, tebak: np.ndarray) -> dict:
    """tebak: prediksi pembanding (rerata label latih lipatan masing-masing), bentuk sama dengan y."""
    from evaluation.affect_metrics import icc31

    hasil = {}
    for j, a in enumerate(AU):
        hasil[f"AU{a}"] = {
            "icc31": round(icc31(y[:, j], p[:, j]), 4),
            "mae": round(float(np.mean(np.abs(y[:, j] - p[:, j]))), 4),
            "mae_tebak_rerata_latih": round(
                float(np.mean(np.abs(y[:, j] - tebak[:, j]))), 4
            ),
            "persen_label_nol": round(100 * float(np.mean(y[:, j] < 0.05)), 1),
        }
    return hasil


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--disfa", default="D:/DISFA")
    ap.add_argument("--keluaran", default=bawaan("runs", "disfa"))
    ap.add_argument(
        "--varian", nargs="+", default=["t90", "t60"], choices=["t90", "t60"]
    )
    ap.add_argument("--geser-detik", type=float, default=0.5)
    ap.add_argument("--lipatan", type=int, default=3)
    ap.add_argument("--epoch", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42, help="seed training (inisialisasi dan urutan batch)")
    ap.add_argument("--seed-lipatan", type=int, default=42, help="seed pembagian fold subjek")
    ap.add_argument("--norm-subjek", action="store_true")
    ap.add_argument("--bobot-nonnol", action="store_true")
    ap.add_argument("--sufiks", default="", help="akhiran nama berkas keluaran")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    periksa_isi(args, "keluaran")
    folder = pastikan_di_luar_repo(args.keluaran)
    disfa = Path(args.disfa)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )

    from data.loaders.subject_split import k_fold_subjects

    data, hitung = {v: {} for v in args.varian}, {}
    for p in sorted((folder / "landmark68").glob("SN*.npz")):
        sid = p.stem
        d, h = jendela_subjek(
            np.load(p)["lm"], label_subjek(disfa, sid), args.geser_detik
        )
        hitung[sid] = h
        for v in args.varian:
            if d[v] is not None:
                x, y = d[v]
                data[v][sid] = (norm_subjek(x) if args.norm_subjek else x, y)
    subjek = sorted(hitung)
    lipatan = k_fold_subjects(subjek, k=args.lipatan, seed=args.seed_lipatan)
    for v in args.varian:
        mulai = time.perf_counter()
        ys, ps, bs, per_lipatan = [], [], [], []
        for k, lp in enumerate(lipatan):
            tr = [s for s in lp["train"] if s in data[v]]
            te = [s for s in lp["test"] if s in data[v]]
            xtr = np.concatenate([data[v][s][0] for s in tr])
            ytr = np.concatenate([data[v][s][1] for s in tr])
            xte = np.concatenate([data[v][s][0] for s in te])
            yte = np.concatenate([data[v][s][1] for s in te])
            p, info = latih_uji(xtr, ytr, xte, args, args.seed + k, device)
            tebak = np.tile(ytr.mean(axis=0), (len(yte), 1))
            bs.append(tebak)
            ys.append(yte)
            ps.append(p)
            per_lipatan.append(
                {
                    "lipatan": k,
                    "subjek_uji": te,
                    "n_latih": int(len(xtr)),
                    "n_uji": int(len(xte)),
                    **info,
                    "metrik": metrik(yte, p, tebak),
                }
            )
            print(v, k, per_lipatan[-1]["metrik"])
        y, p = np.concatenate(ys), np.concatenate(ps)
        ringkas = {}
        for j, a in enumerate(AU):
            icc = [lp["metrik"][f"AU{a}"]["icc31"] for lp in per_lipatan]
            mae = [lp["metrik"][f"AU{a}"]["mae"] for lp in per_lipatan]
            ringkas[f"AU{a}"] = {
                "icc_lipatan_rerata": round(float(np.mean(icc)), 4),
                "icc_lipatan_sd": round(float(np.std(icc, ddof=1)), 4),
                "mae_lipatan_rerata": round(float(np.mean(mae)), 4),
                "mae_lipatan_sd": round(float(np.std(mae, ddof=1)), 4),
            }
        lap = {
            "lingkungan": info_lingkungan(),
            "varian": v,
            "T": 90 if v == "t90" else 60,
            "durasi_jendela_s": DURASI_S,
            "geser_s": args.geser_detik,
            "au": [f"AU{a}" for a in AU],
            "epoch": args.epoch,
            "batch": args.batch,
            "lr": args.lr,
            "seed": args.seed,
            "seed_lipatan": args.seed_lipatan,
            "norm_subjek": bool(args.norm_subjek),
            "bobot_nonnol": bool(args.bobot_nonnol),
            "jendela_per_subjek": hitung,
            "gabungan_uji": metrik(y, p, np.concatenate(bs)),
            "per_lipatan_ringkas": ringkas,
            "per_lipatan": per_lipatan,
            "detik": round(time.perf_counter() - mulai, 1),
        }
        tulis_json(folder / f"v7_au_{v}{args.sufiks}.json", lap)
        np.savez_compressed(folder / f"v7_au_{v}{args.sufiks}_prediksi.npz", y=y, p=p)


if __name__ == "__main__":
    main()
