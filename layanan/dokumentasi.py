"""Mode dokumentasi: pratinjau kamera dengan overlay titik untuk tangkapan layar peneliti.

Adendum ADR-14 (sesi 19). Aturan:

* **Mati secara default.** Hanya menyala bila layanan dijalankan dengan
  ``--mode-dokumentasi`` DAN variabel lingkungan ``MOODIN_MODE_DOKUMENTASI=1``. Dua syarat
  dipakai agar mode ini tidak menyala karena satu argumen yang tertinggal di skrip jalan.
* **Hanya untuk wajah atau tangan peneliti sendiri.** Tidak dipakai saat operasi normal,
  check-in partisipan, atau perekaman validasi.
* **Tidak pernah menyimpan frame.** Modul ini hanya menampilkan frame di jendela
  ``cv2.imshow``. Tidak ada ``imwrite``, ``VideoWriter``, atau penyimpanan lain; tangkapan
  layar diambil peneliti sendiri dengan alat tangkapan layar sistem
  (``tests/test_dokumentasi.py`` memeriksa sumber modul ini).
* Jendela memuat teks "MODE DOKUMENTASI" agar setiap tangkapan layar jelas asalnya.
"""

from __future__ import annotations

import os

import numpy as np

ENV_DOKUMENTASI = "MOODIN_MODE_DOKUMENTASI"
JUDUL = "MoodIn mode dokumentasi (tidak menyimpan frame)"


def diizinkan(flag: bool) -> bool:
    """True hanya bila flag CLI dan variabel lingkungan sama-sama menyalakan mode ini."""
    return bool(flag) and os.environ.get(ENV_DOKUMENTASI) == "1"


class Pratinjau:
    """Jendela pratinjau dengan overlay. Dibuat hanya bila ``diizinkan`` bernilai True."""

    def __init__(self, nama_layanan: str):
        import cv2

        self.cv2 = cv2
        self.nama = nama_layanan
        cv2.namedWindow(JUDUL, cv2.WINDOW_NORMAL)

    def tampil(
        self, bgr: np.ndarray, titik: np.ndarray | None, warna=(80, 220, 120)
    ) -> None:
        cv2 = self.cv2
        gambar = bgr.copy()
        if titik is not None:
            for x, y in np.asarray(titik, np.float64).reshape(-1, 2):
                if np.isfinite(x) and np.isfinite(y):
                    cv2.circle(gambar, (int(round(x)), int(round(y))), 2, warna, -1)
        cv2.rectangle(gambar, (0, 0), (gambar.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(
            gambar,
            f"MODE DOKUMENTASI - {self.nama} - tidak menyimpan frame",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(JUDUL, gambar)
        cv2.waitKey(1)
        del gambar

    def tutup(self) -> None:
        self.cv2.destroyWindow(JUDUL)
