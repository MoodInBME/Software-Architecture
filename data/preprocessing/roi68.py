"""ROI pipi dari 68 landmark iBUG (dlib) untuk CHROM.

``chrom.rerata_rgb_roi`` memakai 468 titik MediaPipe. Jalur uji pendahuluan memakai dlib 68
titik, jadi ROI dibentuk dari titik rahang, hidung, dan bibir: pipi kiri dan pipi kanan.
Dahi tidak dipakai karena 68 titik tidak punya batas atas dahi; menebak batasnya dari alis
mudah menyertakan rambut.
"""

from __future__ import annotations

import numpy as np

# Indeks iBUG-68 (0 dimulai): rahang 0-16, hidung 27-35, mata 36-47, bibir 48-67.
POLIGON_PIPI = {
    "pipi_kiri": (1, 2, 3, 4, 48, 31, 39, 40, 41, 36),
    "pipi_kanan": (15, 14, 13, 12, 54, 35, 42, 47, 46, 45),
}


def rerata_rgb_roi68(bgr: np.ndarray, lm68: np.ndarray) -> np.ndarray:
    """Rerata (R, G, B) di dalam gabungan poligon pipi; NaN bila poligon kosong."""
    import cv2

    if lm68 is None or np.asarray(lm68).shape != (68, 2):
        return np.full(3, np.nan)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    for idx in POLIGON_PIPI.values():
        cv2.fillPoly(mask, [np.round(np.asarray(lm68)[list(idx)]).astype(np.int32)], 1)
    if mask.sum() == 0:
        return np.full(3, np.nan)
    b, g, r, _ = cv2.mean(bgr, mask=mask)
    return np.array([r, g, b])
