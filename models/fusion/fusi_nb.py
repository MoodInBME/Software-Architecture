"""Fusi data primer: naive Bayes tingkat keputusan, TSST (1) vs TSST plasebo (0).

Mengikuti Persamaan 2.5 dan subbab 3.6 naskah revisi 17 (ADR-19, pembaruan 17 Des 2026):

* Luaran jalur ke-k per window adalah kelasnya: tingkat stres (3 kelas) dan kategori mood (5).
* P(x_k | c) diperkirakan dari histogram window partisipan training, ditambah satu hitungan
  per kelas (Laplace, alpha = 1) agar tidak ada peluang nol.
* Prior kedua kondisi dianggap sama karena setiap partisipan menjalani keduanya, sehingga
  keputusan cukup membandingkan hasil kali P(x_k | c). Tidak ada bobot fusi yang dilatih.
* Evaluasi leave-one-subject-out. Skor log-likelihood ratio (TSST lawan plasebo) dipakai untuk
  AUROC. Balanced accuracy ikut dilaporkan karena gerbang mutu bisa membuang window satu
  kondisi lebih banyak, sehingga jumlah window per kondisi tidak seimbang.

Modul ini hanya menerima kelas luaran per window, bukan data mentah peserta.
"""

from __future__ import annotations

import numpy as np

from models.fusion.fusi_lr import KELAS_STRES, _lipatan_loso, auroc
from models.st_gcn_graph_tran.labels import MOOD_CLASSES

N_KELAS = {"stres": len(KELAS_STRES), "mood": len(MOOD_CLASSES)}
JALUR_FUSI = ("stres", "mood")
JALUR_FISIOLOGIS = ("stres",)


def _cek(kelas: dict, y: np.ndarray, jalur: tuple[str, ...]) -> dict[str, np.ndarray]:
    out = {}
    for k in jalur:
        x = np.asarray(kelas[k])
        if x.shape != y.shape:
            raise ValueError(f"kelas {k} harus sepanjang y")
        if not np.issubdtype(x.dtype, np.integer) or x.min() < 0 or x.max() >= N_KELAS[k]:
            raise ValueError(f"kelas {k} harus bilangan bulat 0..{N_KELAS[k] - 1}")
        out[k] = x
    return out


def latih(
    kelas: dict, y: np.ndarray, jalur=JALUR_FUSI, alpha: float = 1.0
) -> dict[str, np.ndarray]:
    """log P(x_k | c) per jalur, bentuk (2, n_kelas): baris 0 plasebo, baris 1 TSST."""
    y = np.asarray(y)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("y harus memuat kedua kondisi, 0 (plasebo) dan 1 (TSST)")
    if alpha <= 0:
        raise ValueError("alpha harus positif")
    kelas = _cek(kelas, y, jalur)
    log_p = {}
    for k, x in kelas.items():
        hitung = np.stack(
            [np.bincount(x[y == c], minlength=N_KELAS[k]) for c in (0, 1)]
        ) + alpha
        log_p[k] = np.log(hitung / hitung.sum(axis=1, keepdims=True))
    return log_p


def skor_llr(log_p: dict[str, np.ndarray], kelas: dict) -> np.ndarray:
    """Jumlah log P(x_k | TSST) - log P(x_k | plasebo); positif berarti TSST."""
    return sum(
        log_p[k][1, np.asarray(kelas[k])] - log_p[k][0, np.asarray(kelas[k])]
        for k in log_p
    )


def evaluasi_loso(
    kelas: dict, y: np.ndarray, subjek: np.ndarray, jalur=JALUR_FUSI, alpha: float = 1.0
) -> dict:
    """Tiap partisipan sekali jadi test; histogram hanya dari window partisipan training."""
    y = np.asarray(y, int)
    subjek = np.asarray(subjek)
    kelas = _cek(kelas, y, jalur)
    skor = np.full(len(y), np.nan)
    for s, tr, te in _lipatan_loso(subjek):
        if len(np.unique(y[tr])) < 2:
            raise ValueError(f"fold tanpa partisipan {s} hanya berisi satu kondisi")
        log_p = latih({k: x[tr] for k, x in kelas.items()}, y[tr], jalur, alpha)
        skor[te] = skor_llr(log_p, {k: x[te] for k, x in kelas.items()})
    # Skor tepat 0 (hasil kali sama) diputuskan plasebo.
    tebak = (skor > 0).astype(int)
    return {
        "n_window": int(len(y)),
        "n_partisipan": int(len(np.unique(subjek))),
        "auroc": auroc(y, skor),
        "balanced_accuracy": float(
            np.mean([np.mean(tebak[y == c] == c) for c in (0, 1)])
        ),
        "skor_llr": skor.tolist(),
    }


def bandingkan(tabel: dict[str, np.ndarray], alpha: float = 1.0) -> dict:
    """Fusi dua jalur vs jalur fisiologis saja. ``tabel``: kolom stres, mood, y, subjek."""
    out = {}
    for nama, jalur in (("fusi", JALUR_FUSI), ("fisiologis", JALUR_FISIOLOGIS)):
        r = evaluasi_loso(tabel, tabel["y"], tabel["subjek"], jalur, alpha)
        r["jalur"] = list(jalur)
        out[nama] = r
    out["selisih_auroc"] = out["fusi"]["auroc"] - out["fisiologis"]["auroc"]
    return out
