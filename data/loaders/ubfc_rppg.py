"""Pembaca UBFC-rPPG DATASET_2: subjectN/vid.avi dan subjectN/ground_truth.txt.

Menurut readme dataset, ground_truth.txt berisi tiga baris: sinyal PPG kontak, HR dari
oksimeter, dan cap waktu (detik). Penulis dataset menilai HR rPPG terhadap HR yang dihitung
dari PPG kontak, bukan terhadap HR oksimeter, jadi acuan di sini juga dari PPG kontak.

Readme DATASET_2: citra wajah subjek 21 dan 27 tidak boleh muncul di publikasi, presentasi,
atau laporan. Modul ini tidak menyimpan citra; aturan itu berlaku bila ada yang menampilkan frame.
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

    @property
    def fs(self) -> float:
        """Laju sampel rata-rata dari cap waktu; cap waktu di berkas dibulatkan, jadi median selisih kurang tepat."""
        if self.t.size < 2 or not np.all(np.diff(self.t) > 0):
            raise ValueError("Cap waktu tidak naik; laju sampel tidak bisa ditentukan.")
        return float((self.t.size - 1) / (self.t[-1] - self.t[0]))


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
    return AcuanUBFCrPPG(ppg, hr, t)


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
