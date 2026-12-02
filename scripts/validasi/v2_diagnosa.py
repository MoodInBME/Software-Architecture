"""V2 diagnosa: matriks kebingungan lima kategori dari bobot lipatan V2 yang sudah ada.

Tidak melatih ulang dan tidak menyetel apa pun. Skrip memuat ulang pembagian GroupKFold
yang sama dengan ``v2_afew_stgcn.py`` (urutan manifest dan grup aktor sama, GroupKFold
deterministik), memuat ``stgcn_va_T<T>_<arsitektur>_lipatan<k>.pt``, lalu menghitung pada
data uji setiap lipatan:

* matriks kebingungan 5 x 5 (baris label Tabel 3.3, kolom prediksi), digabung atas lipatan;
* sebaran label dan prediksi per kategori, serta kategori yang tidak pernah muncul di label;
* rerata dan simpangan baku valensi-arousal label dan prediksi, untuk melihat apakah
  prediksi menyusut ke rerata atau bergeser ke satu kuadran;
* sebaran prediksi VA per kategori label (rerata v dan a), untuk melihat ke arah mana
  setiap kategori salah dipetakan.

Hasil hanya angka agregat, ditulis di luar repo.

    python -m scripts.validasi.v2_diagnosa --T 90 --bobot D:/moodin_runs/v2_b3/T90 --keluaran D:/moodin_runs/v2_diagnosa/T90
"""

from __future__ import annotations

import argparse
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


def matriks(lab: np.ndarray, pre: np.ndarray, n: int = 5) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int64)
    for a, b in zip(lab, pre):
        m[int(a), int(b)] += 1
    return m


def va_per_kelas(lab: np.ndarray, va: np.ndarray, nama) -> dict:
    """Rerata (v, a) per kategori label; None untuk kategori yang tidak muncul."""
    return {
        nama[k]: (va[lab == k].mean(0).round(3).tolist() if (lab == k).any() else None)
        for k in range(len(nama))
    }


def prediksi(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """VA prediksi dan VA label untuk jendela yang berlabel VA."""
    p_all, t_all = [], []
    model.eval()
    with torch.no_grad():
        for x, va, has_va, _au, _aum, m in loader:
            keep = has_va > 0
            if not keep.any():
                continue
            out = model(x[keep].to(device), frame_mask=m[keep].to(device))["va"]
            p_all.append(out.float().cpu().clamp(-1, 1).numpy())
            t_all.append(va[keep].numpy())
    return np.concatenate(p_all), np.concatenate(t_all)


def jalankan(args) -> dict:
    import yaml
    from sklearn.model_selection import GroupKFold
    from torch.utils.data import DataLoader, Subset

    from data.loaders.affect_landmark_dataset import AffectLandmarkDataset
    from models.st_gcn_graph_tran.labels import MOOD_CLASSES
    from models.st_gcn_graph_tran.mood_rules import MOOD_GAP_ID, mood_id_function
    from models.st_gcn_graph_tran.train import build_model
    from scripts.validasi.v2_afew_stgcn import metrik_kelas

    folder = pastikan_di_luar_repo(args.keluaran)
    with open(REPO / "models/st_gcn_graph_tran/config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["head_type"] = "va"
    cfg["data"]["window_frames"] = args.T
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    ds = AffectLandmarkDataset(
        args.manifest,
        au_list=[],
        clip_len=args.T,
        return_frame_mask=True,
        max_filled=1.0,
    )
    grup = np.array([it["subject"] for _, it, _ in ds.items])
    label_fn = mood_id_function("tabel33", kind="label")
    pred_fn = mood_id_function("tabel33", kind="prediction")

    def ke_kelas(va, fn):
        return np.array([fn(v, a) for v, a in va], dtype=np.int64)

    gabung = np.zeros((5, 5), dtype=np.int64)
    per_lipatan, semua_lab, semua_pre, semua_vp = [], [], [], []
    va_lab_all, va_pre_all = [], []
    n_celah = 0
    lipatan = GroupKFold(n_splits=args.lipatan).split(np.zeros(len(ds)), groups=grup)
    for k, (_tr, te) in enumerate(lipatan):
        berkas = (
            Path(args.bobot) / f"stgcn_va_T{args.T}_{args.arsitektur}_lipatan{k}.pt"
        )
        ck = torch.load(berkas, map_location="cpu", weights_only=True)
        model = build_model(cfg)
        model.load_state_dict(ck["model"])
        model.to(device)
        dl = DataLoader(
            Subset(ds, te), batch_size=args.batch, shuffle=False, num_workers=0
        )
        p_te, t_te = prediksi(model, dl, device)
        lab = ke_kelas(t_te, label_fn)
        ok = lab != MOOD_GAP_ID
        n_celah += int((~ok).sum())
        lab, pre, vp = lab[ok], ke_kelas(p_te, pred_fn)[ok], p_te[ok]
        m = matriks(lab, pre)
        gabung += m
        r = {
            "lipatan": k,
            "n_uji": int(lab.size),
            "akurasi_5_kelas": float((lab == pre).mean()) if lab.size else None,
            **{a: b for a, b in metrik_kelas(lab, pre).items() if a != "kelas_dinilai"},
            "matriks": m.tolist(),
        }
        per_lipatan.append(r)
        semua_lab.append(lab)
        semua_pre.append(pre)
        semua_vp.append(vp)
        va_lab_all.append(t_te)
        va_pre_all.append(p_te)
        print({a: b for a, b in r.items() if a != "matriks"})

    lab, pre, vp = (
        np.concatenate(semua_lab),
        np.concatenate(semua_pre),
        np.concatenate(semua_vp),
    )
    va_lab_all, va_pre_all = np.concatenate(va_lab_all), np.concatenate(va_pre_all)
    sebaran_label = {MOOD_CLASSES[i]: int((lab == i).sum()) for i in range(5)}
    recall = {
        MOOD_CLASSES[i]: (
            float(gabung[i, i] / gabung[i].sum()) if gabung[i].sum() else None
        )
        for i in range(5)
    }
    hasil = {
        "lingkungan": info_lingkungan(),
        "T": args.T,
        "kelas": MOOD_CLASSES,
        "n_jendela_uji_berlabel": int(lab.size),
        "n_celah_dikeluarkan": n_celah,
        "sebaran_label": sebaran_label,
        "sebaran_prediksi": {MOOD_CLASSES[i]: int((pre == i).sum()) for i in range(5)},
        "kategori_tidak_muncul_di_label": [
            m for m, n in sebaran_label.items() if n == 0
        ],
        "matriks_kebingungan_baris_label_kolom_prediksi": gabung.tolist(),
        "recall_per_kategori": recall,
        "va_label": {
            "rerata": va_lab_all.mean(0).round(3).tolist(),
            "sd": va_lab_all.std(0).round(3).tolist(),
        },
        "va_prediksi": {
            "rerata": va_pre_all.mean(0).round(3).tolist(),
            "sd": va_pre_all.std(0).round(3).tolist(),
        },
        "va_prediksi_per_kategori_label": va_per_kelas(lab, vp, MOOD_CLASSES),
        "per_lipatan": per_lipatan,
    }
    tulis_json(folder / f"v2_diagnosa_T{args.T}.json", hasil)
    return hasil


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--manifest", help="bawaan: <runs>/prepared/afew-va-T<T>/manifest.json"
    )
    ap.add_argument("--T", type=int, required=True)
    ap.add_argument("--bobot", help="folder bobot V2; bawaan: <runs>/v2_b3/T<T>")
    ap.add_argument("--keluaran", help="bawaan: <runs>/v2_diagnosa/T<T>")
    ap.add_argument("--arsitektur", choices=("b3", "lama"), default="b3")
    ap.add_argument("--lipatan", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    args.manifest = args.manifest or bawaan(
        "runs", "prepared", f"afew-va-T{args.T}", "manifest.json"
    )
    args.bobot = args.bobot or bawaan("runs", "v2_b3", f"T{args.T}")
    args.keluaran = args.keluaran or bawaan("runs", "v2_diagnosa", f"T{args.T}")
    periksa_isi(args, "manifest", "keluaran")
    jalankan(args)


if __name__ == "__main__":
    main()
