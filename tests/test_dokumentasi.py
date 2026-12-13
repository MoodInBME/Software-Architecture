"""Mode dokumentasi: mati secara default, dua syarat untuk menyala, tidak pernah menyimpan frame."""

import ast
from pathlib import Path

from layanan import dokumentasi as D

AKAR = Path(__file__).resolve().parents[1]


def test_butuh_flag_dan_env(monkeypatch):
    monkeypatch.delenv(D.ENV_DOKUMENTASI, raising=False)
    assert not D.diizinkan(False) and not D.diizinkan(True)
    monkeypatch.setenv(D.ENV_DOKUMENTASI, "1")
    assert D.diizinkan(True) and not D.diizinkan(False)
    monkeypatch.setenv(D.ENV_DOKUMENTASI, "ya")
    assert not D.diizinkan(True)


def test_tidak_ada_penyimpanan_frame_di_layanan_kamera():
    # Diperiksa pada pohon sintaks, bukan teks, agar docstring yang menyebut larangan ini lolos.
    terlarang = {"imwrite", "VideoWriter", "save", "savez", "tofile", "imsave"}
    for f in ("layanan/dokumentasi.py", "layanan/gestur.py", "layanan/inferensi.py"):
        pohon = ast.parse((AKAR / f).read_text(encoding="utf-8"))
        nama = {n.attr for n in ast.walk(pohon) if isinstance(n, ast.Attribute)}
        nama |= {n.id for n in ast.walk(pohon) if isinstance(n, ast.Name)}
        assert not (nama & terlarang), (f, nama & terlarang)


def test_bawaan_kamera_gestur_sim_dan_env(monkeypatch):
    import sys

    from layanan import gestur as G

    tangkap = {}
    monkeypatch.setattr(G, "jalankan", lambda a: tangkap.setdefault("a", a))
    monkeypatch.delenv(G.ENV_KAMERA, raising=False)
    monkeypatch.setattr(sys, "argv", ["gestur"])
    G.main()
    assert tangkap["a"].kamera == "sim" and tangkap["a"].mode_dokumentasi is False
    monkeypatch.setenv(G.ENV_KAMERA, "csi:0")
    tangkap.clear()
    G.main()
    assert tangkap["a"].kamera == "csi:0"
