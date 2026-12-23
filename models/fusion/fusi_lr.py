"""Fusi data primer: logistic regression biner sesi TSST (1) vs TSST plasebo (0).

Status 17 Des 2026: digantikan naive Bayes di ``fusi_nb.py`` (ADR-19, naskah revisi 17).
Modul ini disimpan sebagai pembanding dan sumber ``auroc``, ``gabung_kali``, dan lipatan LOSO.
Jangan dihapus: ``fusi_nb.py`` mengimpor ``auroc`` dan ``_lipatan_loso`` dari modul ini.

Keputusan bimbingan 8 Des 2026 (ADR-15 usulan, subbab 3.6 naskah revisi 12):

* Model jalur stres dan jalur mood tetap ditraining terpisah pada data sekunder.
* Fusi hanya ditraining dan diuji pada data primer. Satu sampel = satu sesi laboratorium.
  Fitur sesi = mean probabilitas tiga kelas stres (Normal/Rileks, Stres Ringan, Stres Akut)
  dan mean valence dan arousal atas window di fase tugas. Target = kondisi sesi.
* Evaluasi leave-one-subject-out (LOSO, kedua sesi satu partisipan keluar bersama), AUROC
  dari prediksi test yang dikumpulkan. Pembanding: LR yang sama dengan fitur jalur
  fisiologis saja (tiga probabilitas stres).
* Probabilitas tiga kelas stres dikalibrasi dengan temperature scaling yang dicocokkan
  hanya pada fold training. Keluaran LR fusi bisa dikalibrasi Platt, juga hanya pada fold
  training (validasi silang dalam di partisipan training).
* Tampilan cermin memakai perkalian probabilitas (``gabung_kali``), bukan LR, karena LR
  butuh label sesi yang hanya ada di laboratorium.

Logistic regression, Platt, dan AUROC ditulis dengan NumPy (IRLS dengan penalti L2) agar
tidak menambah dependensi dan bisa diuji tanpa scikit-learn. Dengan sekitar 40 sesi,
koefisien bisa tidak stabil; penalti L2 (``lam``) bawaan 1,0 pada fitur terstandardisasi.
Modul ini tidak menyimpan data peserta; masukan dan keluaran hanya angka agregat.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

KELAS_STRES = ("Normal/Rileks", "Stres Ringan", "Stres Akut")
FITUR_FUSI = ("p_normal", "p_ringan", "p_akut", "valence", "arousal")
FITUR_FISIOLOGIS = ("p_normal", "p_ringan", "p_akut")


# ---------------------------------------------------------------- regresi logistik


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * z))


@dataclass
class RegresiLogistik:
    """LR biner L2 dengan standardisasi fitur dari data training. Intersep tidak dipenalti."""

    lam: float = 1.0
    maks_iter: int = 100
    toleransi: float = 1e-8
    mean_: np.ndarray | None = field(default=None, repr=False)
    sd_: np.ndarray | None = field(default=None, repr=False)
    w_: np.ndarray | None = field(default=None, repr=False)

    def latih(self, X: np.ndarray, y: np.ndarray) -> "RegresiLogistik":
        X = np.asarray(X, np.float64)
        y = np.asarray(y, np.float64)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X harus (n, d) dan y (n,)")
        if set(np.unique(y)) - {0.0, 1.0}:
            raise ValueError("y harus biner 0/1")
        self.mean_ = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        Z = np.hstack([np.ones((X.shape[0], 1)), (X - self.mean_) / self.sd_])
        w = np.zeros(Z.shape[1])
        pen = np.full(Z.shape[1], self.lam)
        pen[0] = 0.0
        for _ in range(self.maks_iter):
            p = _sigmoid(Z @ w)
            g = Z.T @ (p - y) + pen * w
            H = (
                (Z * (p * (1 - p))[:, None]).T @ Z
                + np.diag(pen)
                + 1e-9 * np.eye(len(w))
            )
            langkah = np.linalg.solve(H, g)
            w -= langkah
            if float(np.max(np.abs(langkah))) < self.toleransi:
                break
        self.w_ = w
        return self

    def skor(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("model belum ditraining")
        Z = (np.asarray(X, np.float64) - self.mean_) / self.sd_
        return self.w_[0] + Z @ self.w_[1:]

    def peluang(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(self.skor(X))


def auroc(y: np.ndarray, skor: np.ndarray) -> float:
    """AUROC dari statistik Mann-Whitney (nilai seri dihitung setengah). NaN bila satu kelas."""
    y = np.asarray(y).astype(bool)
    s = np.asarray(skor, np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    urut = np.argsort(s, kind="mergesort")
    peringkat = np.empty(s.size)
    s_urut = s[urut]
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s_urut[j + 1] == s_urut[i]:
            j += 1
        peringkat[urut[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((peringkat[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


# ---------------------------------------------------------------- kalibrasi


def cocokkan_temperatur(logit: np.ndarray, y: np.ndarray, batas=(0.05, 20.0)) -> float:
    """Temperatur T yang meminimalkan NLL softmax(logit / T) pada data training."""
    from scipy.optimize import minimize_scalar

    logit = np.asarray(logit, np.float64)
    y = np.asarray(y, int)

    def nll(log_t: float) -> float:
        z = logit / math.exp(log_t)
        z = z - z.max(axis=1, keepdims=True)
        lse = np.log(np.exp(z).sum(axis=1))
        return float(np.mean(lse - z[np.arange(len(y)), y]))

    r = minimize_scalar(
        nll, bounds=(math.log(batas[0]), math.log(batas[1])), method="bounded"
    )
    return float(math.exp(r.x))


def softmax_temperatur(logit: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(logit, np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


@dataclass
class Platt:
    """Platt scaling: LR satu dimensi pada skor, dicocokkan pada skor out-of-fold training."""

    model: RegresiLogistik = field(default_factory=lambda: RegresiLogistik(lam=1e-3))

    def latih(self, skor: np.ndarray, y: np.ndarray) -> "Platt":
        self.model.latih(np.asarray(skor, np.float64)[:, None], y)
        return self

    def peluang(self, skor: np.ndarray) -> np.ndarray:
        return self.model.peluang(np.asarray(skor, np.float64)[:, None])


# ---------------------------------------------------------------- data sesi


def agregat_sesi(
    p_stres: np.ndarray, valence: np.ndarray, arousal: np.ndarray
) -> np.ndarray:
    """Satu baris fitur sesi dari window fase tugas: mean p tiga kelas, valence, arousal."""
    p = np.asarray(p_stres, np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape[0] == 0:
        raise ValueError("p_stres harus (n_window >= 1, 3)")
    return np.concatenate(
        [p.mean(axis=0), [float(np.mean(valence)), float(np.mean(arousal))]]
    )


def _lipatan_loso(subjek: np.ndarray):
    for s in np.unique(subjek):
        test = subjek == s
        yield s, ~test, test


def _skor_dalam(X, y, subjek, lam) -> np.ndarray:
    """Skor out-of-fold LOSO di dalam data training, untuk mencocokkan Platt."""
    out = np.full(len(y), np.nan)
    for _, tr, te in _lipatan_loso(subjek):
        if len(np.unique(y[tr])) < 2:
            continue
        out[te] = RegresiLogistik(lam=lam).latih(X[tr], y[tr]).skor(X[te])
    return out


def evaluasi_loso(
    X: np.ndarray,
    y: np.ndarray,
    subjek: np.ndarray,
    lam: float = 1.0,
    platt: bool = False,
) -> dict:
    """LOSO: tiap partisipan sekali jadi test. Return AUROC terkumpul dan peluang per sesi.

    Bila ``platt``, skor test dikalibrasi Platt yang dicocokkan pada skor out-of-fold
    LOSO dalam partisipan training saja (tidak pernah melihat partisipan test).
    """
    X = np.asarray(X, np.float64)
    y = np.asarray(y, int)
    subjek = np.asarray(subjek)
    p = np.full(len(y), np.nan)
    for s, tr, te in _lipatan_loso(subjek):
        if len(np.unique(y[tr])) < 2:
            raise ValueError(f"fold tanpa partisipan {s} hanya berisi satu kelas")
        m = RegresiLogistik(lam=lam).latih(X[tr], y[tr])
        if platt:
            oof = _skor_dalam(X[tr], y[tr], subjek[tr], lam)
            ok = np.isfinite(oof)
            p[te] = Platt().latih(oof[ok], y[tr][ok]).peluang(m.skor(X[te]))
        else:
            p[te] = m.peluang(X[te])
    eps = 1e-12
    return {
        "n_sesi": int(len(y)),
        "n_partisipan": int(len(np.unique(subjek))),
        "auroc": auroc(y, p),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(
            -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
        ),
        "peluang": p.tolist(),
    }


def bandingkan(
    tabel: dict[str, np.ndarray], lam: float = 1.0, platt: bool = False
) -> dict:
    """LR fusi (lima fitur) vs LR jalur fisiologis saja (tiga probabilitas stres).

    ``tabel`` berisi kolom ``FITUR_FUSI``, ``y`` (TSST 1, plasebo 0), dan ``subjek``.
    """
    y, subjek = np.asarray(tabel["y"], int), np.asarray(tabel["subjek"])
    out = {}
    for nama, kolom in (("fusi", FITUR_FUSI), ("fisiologis", FITUR_FISIOLOGIS)):
        X = np.column_stack([np.asarray(tabel[k], np.float64) for k in kolom])
        r = evaluasi_loso(X, y, subjek, lam=lam, platt=platt)
        r["fitur"] = list(kolom)
        out[nama] = r
    out["selisih_auroc"] = out["fusi"]["auroc"] - out["fisiologis"]["auroc"]
    return out


# ---------------------------------------------------------------- tampilan cermin


def gabung_kali(p_stres: np.ndarray, p_mood: np.ndarray) -> dict:
    """Peluang gabungan untuk tampilan cermin: P(stres, mood) = P(stres) x P(mood).

    Perkalian mengasumsikan dua jalur saling bebas, asumsi yang tidak diuji di sini; nilainya
    dipakai sebagai tingkat keyakinan tampilan, bukan sebagai peluang terkalibrasi.
    """
    ps = np.asarray(p_stres, np.float64)
    pm = np.asarray(p_mood, np.float64)
    if ps.ndim != 1 or pm.ndim != 1 or ps.size != 3:
        raise ValueError("p_stres harus (3,) dan p_mood (k,)")
    if np.any(ps < 0) or np.any(pm < 0):
        raise ValueError("peluang tidak boleh negatif")
    ps, pm = ps / ps.sum(), pm / pm.sum()
    gab = np.outer(ps, pm)
    i, j = np.unravel_index(int(np.argmax(gab)), gab.shape)
    return {
        "indeks_stres": int(i),
        "indeks_mood": int(j),
        "keyakinan": float(gab[i, j]),
    }
