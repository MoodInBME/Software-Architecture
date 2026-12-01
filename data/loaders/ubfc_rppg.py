"""Pembaca UBFC-rPPG DATASET_2: subjectN/vid.avi dan subjectN/ground_truth.txt.

Menurut readme dataset, ground_truth.txt berisi tiga baris: sinyal PPG kontak, HR dari
oksimeter, dan cap waktu (detik). Penulis dataset menilai HR rPPG terhadap HR yang dihitung
dari PPG kontak, bukan terhadap HR oksimeter, jadi acuan di sini juga dari PPG kontak.

Readme DATASET_2: citra wajah subjek 21 dan 27 tidak boleh muncul di publikasi, presentasi,
atau laporan. Modul ini tidak menyimpan citra; aturan itu berlaku bila ada yang menampilkan frame.

Cap waktu di berkas tidak seragam: selisihnya bergeser antara sekitar 33 dan 43 ms, ada celah
sampai sekitar 1 detik (sampel hilang), dan di beberapa subjek dua sampel berurutan memakai cap
waktu yang sama. Karena itu PPG tidak boleh dianggap bercuplik seragam. ``seragam`` menggabungkan
cap waktu ganda (rerata PPG pada waktu yang sama) lalu menginterpolasi ke kisi waktu seragam,
sehingga jendela HR acuan jatuh pada detik yang sama dengan jendela video.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SUBJEK_TANPA_CITRA = ("subject21", "subject27")


@dataclass
class AcuanUBFCrPPG:
    ppg: np.ndarray
    hr_oksimeter: np.ndarray
    t: np.ndarray

    def __post_init__(self):
        self.ppg = np.asarray(self.ppg, dtype=np.float64)
        self.hr_oksimeter = np.asarray(self.hr_oksimeter, dtype=np.float64)
        self.t = np.asarray(self.t, dtype=np.float64)
        if not (self.ppg.size == self.hr_oksimeter.size == self.t.size):
            raise ValueError(
                f"Panjang berbeda: PPG {self.ppg.size}, HR {self.hr_oksimeter.size}, "
                f"waktu {self.t.size}."
            )
        turun = np.flatnonzero(np.diff(self.t) < 0)
        if turun.size:
            i = int(turun[0])
            raise ValueError(
                f"Cap waktu turun di indeks {i + 1} ({self.t[i]:.3f} s ke {self.t[i + 1]:.3f} s); "
                f"{turun.size} selisih negatif. Berkas rusak atau urutan baris tertukar."
            )

    @property
    def n_duplikat(self) -> int:
        """Jumlah pasangan sampel berurutan dengan cap waktu sama."""
        return int(np.count_nonzero(np.diff(self.t) == 0))

    @property
    def celah_maks_s(self) -> float:
        return float(np.diff(np.unique(self.t)).max()) if self.t.size > 1 else 0.0

    @property
    def fs(self) -> float:
        """Laju sampel rata-rata dari cap waktu unik.

        Rerata dipakai, bukan median: median selisih di berkas ini bisa 41 ms padahal laju
        sebenarnya 29 Hz, karena selisihnya berselang-seling.
        """
        u = np.unique(self.t)
        if u.size < 2:
            raise ValueError(
                "Kurang dari dua cap waktu berbeda; laju sampel tidak bisa ditentukan."
            )
        return float((u.size - 1) / (u[-1] - u[0]))

    def gabung_duplikat(self) -> "AcuanUBFCrPPG":
        """Satu sampel per cap waktu; PPG dan HR pada cap waktu sama dirata-rata."""
        u, inv, n = np.unique(self.t, return_inverse=True, return_counts=True)
        if u.size == self.t.size:
            return self
        ppg = np.bincount(inv, weights=self.ppg) / n
        hr = np.bincount(inv, weights=self.hr_oksimeter) / n
        return AcuanUBFCrPPG(ppg, hr, u)

    def seragam(self, fs: float | None = None) -> tuple[np.ndarray, float]:
        """PPG pada kisi waktu seragam mulai cap waktu pertama.

        ``fs`` diisi fps video agar sampel ke-k acuan dan frame ke-k video berada pada detik
        yang sama. Tanpa ``fs``, laju diambil dari median selisih cap waktu unik. Nilai di
        antara sampel diinterpolasi linear, termasuk di celah sampel hilang.
        """
        g = self.gabung_duplikat()
        if g.t.size < 2:
            raise ValueError(
                "Kurang dari dua cap waktu berbeda; tidak bisa diinterpolasi."
            )
        if fs is None:
            fs = 1.0 / float(np.median(np.diff(g.t)))
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"fs harus positif, didapat {fs}.")
        n = int(np.floor((g.t[-1] - g.t[0]) * fs)) + 1
        kisi = g.t[0] + np.arange(n) / fs
        return np.interp(kisi, g.t, g.ppg), float(fs)


def baca_ground_truth(path) -> AcuanUBFCrPPG:
    baris = [
        b for b in Path(path).read_text(encoding="utf-8").splitlines() if b.strip()
    ]
    if len(baris) < 3:
        raise ValueError(f"{path}: {len(baris)} baris, diharapkan 3 (PPG, HR, waktu).")
    ppg, hr, t = (np.array(b.split(), dtype=np.float64) for b in baris[:3])
    if not (len(ppg) == len(hr) == len(t)):
        raise ValueError(
            f"{path}: panjang baris berbeda (PPG {len(ppg)}, HR {len(hr)}, waktu {len(t)})."
        )
    try:
        return AcuanUBFCrPPG(ppg, hr, t)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e


def _nomor(nama: str) -> int:
    m = re.search(r"\d+", nama)
    return int(m.group()) if m else 0


def daftar_subjek(root) -> list[tuple[str, Path, Path]]:
    """(nama, vid.avi, ground_truth.txt) untuk setiap subjek lengkap, urut nomor subjek."""
    out = []
    for d in sorted(Path(root).glob("subject*"), key=lambda p: _nomor(p.name)):
        vid, gt = d / "vid.avi", d / "ground_truth.txt"
        if vid.exists() and gt.exists():
            out.append((d.name, vid, gt))
    return out
