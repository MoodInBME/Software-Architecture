"""STC-rPPG. Kelas model dimuat saat diakses, agar constants dan postprocessing bisa diimpor tanpa torch."""

from importlib import import_module

_LOKASI = {
    "STCrPPG": ".model",
    "FSFE": ".fsfe",
    "STFE": ".stfe",
    "rPPGPredictor": ".predictor",
    "STCHybridLoss": ".loss",
    "DiTAC": ".ditac",
}

__all__ = list(_LOKASI)


def __getattr__(nama):
    if nama in _LOKASI:
        return getattr(import_module(_LOKASI[nama], __name__), nama)
    raise AttributeError(f"module {__name__!r} has no attribute {nama!r}")
