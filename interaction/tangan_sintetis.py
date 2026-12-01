"""Titik sendi tangan sintetis (21, 2) untuk uji dan mode simulasi layanan gestur.

Satuan tangan: pergelangan di (0, 0), pangkal jari tengah di (0, 1), sumbu y ke atas; hasil
dipetakan ke koordinat gambar [0, 1] dengan ``pusat`` dan ``skala``. Bentuknya cukup untuk
memicu fitur di ``gesture_features`` (jari lurus, cubit, telapak terbuka), bukan model
anatomi.
"""

from __future__ import annotations

import numpy as np

_MCP = {5: (-0.3, 1.0), 9: (0.0, 1.0), 13: (0.3, 0.95), 17: (0.55, 0.85)}


def _jari(mcp, lurus):
    x, y = _MCP[mcp]
    if lurus:
        return [(x, y), (x, y + 0.45), (x, y + 0.75), (x, y + 1.0)]
    return [(x, y), (x, y + 0.35), (x + 0.02, y + 0.15), (x + 0.02, y - 0.05)]


def tangan(
    jari=(True, True, True, True), ibu_terbuka=True, cubit=None, pusat=(0.5, 0.6), skala=0.12
):
    """Titik (21, 2) koordinat gambar [0, 1]. cubit = rasio jarak ujung ibu jari-telunjuk."""
    pts = [(0.0, 0.0)]
    if ibu_terbuka:
        pts += [(-0.35, 0.25), (-0.6, 0.4), (-0.85, 0.5), (-1.15, 0.6)]
    else:
        pts += [(-0.3, 0.25), (-0.35, 0.45), (-0.25, 0.55), (-0.1, 0.6)]
    for k, mcp in enumerate((5, 9, 13, 17)):
        pts += _jari(mcp, jari[k])
    a = np.asarray(pts, dtype=np.float64)
    if cubit is not None:
        a[6:9] = [(-0.35, 1.4), (-0.5, 1.55), (-0.65, 1.45)]  # telunjuk menekuk ke depan
        a[4] = a[8] + np.array([-cubit, 0.0])
    img = np.empty_like(a)
    img[:, 0] = pusat[0] + skala * a[:, 0]
    img[:, 1] = pusat[1] - skala * a[:, 1]
    return img




def telapak(pusat=(0.5, 0.6)) -> np.ndarray:
    return tangan(pusat=pusat)


def tunjuk(pusat=(0.5, 0.6)) -> np.ndarray:
    return tangan(jari=(True, False, False, False), ibu_terbuka=False, pusat=pusat)


def cubit(rasio: float, pusat=(0.5, 0.6)) -> np.ndarray:
    return tangan(jari=(True, False, False, False), ibu_terbuka=False, cubit=rasio, pusat=pusat)
