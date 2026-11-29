"""Utilitas bersama skrip validasi: semua keluaran wajib di luar repo (bawaan D:/moodin_runs)."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def pastikan_di_luar_repo(path: str) -> Path:
    """Path keluaran yang sudah dibuat foldernya. Galat bila berada di dalam repo."""
    p = Path(path).expanduser().resolve()
    if p == REPO or p.is_relative_to(REPO):
        raise SystemExit(
            f"Keluaran {p} berada di dalam repo; simpan di D:/moodin_runs/."
        )
    (p if p.suffix == "" else p.parent).mkdir(parents=True, exist_ok=True)
    return p


def info_lingkungan() -> dict:
    """Ringkasan versi untuk dicatat di setiap hasil (tanpa data pribadi)."""
    d = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "waktu": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        import torch

        d["torch"] = torch.__version__
        d["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        d["torch"] = None
    try:
        d["git"] = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        d["git"] = None
    return d


KUNCI_JALUR = ("ubfc_rppg", "ubfc_phys", "w300", "afew_va", "runs", "models")


def baca_jalur(berkas: Path | None = None) -> dict[str, Path]:
    """Lokasi data dari config/paths.local.yaml. Galat berisi langkah perbaikan bila belum ada."""
    import yaml

    berkas = Path(berkas) if berkas else REPO / "config" / "paths.local.yaml"
    if not berkas.exists():
        raise SystemExit(
            f"{berkas} belum ada. Salin config/paths.example.yaml ke config/paths.local.yaml, "
            "lalu isi lokasi data di komputer ini."
        )
    isi = yaml.safe_load(berkas.read_text(encoding="utf-8")) or {}
    tak_dikenal = sorted(set(isi) - set(KUNCI_JALUR))
    if tak_dikenal:
        raise SystemExit(f"{berkas}: kunci {tak_dikenal} tidak dikenal. Pilihan: {list(KUNCI_JALUR)}.")
    return {k: Path(v) for k, v in isi.items() if v}


def jalur(kunci: str, berkas: Path | None = None) -> Path:
    """Satu lokasi data, mis. jalur("afew_va"). Galat bila kunci tidak diisi."""
    if kunci not in KUNCI_JALUR:
        raise KeyError(f"Kunci jalur {kunci!r} tidak dikenal. Pilihan: {list(KUNCI_JALUR)}")
    isi = baca_jalur(berkas)
    if kunci not in isi:
        raise SystemExit(f"Kunci {kunci!r} belum diisi di config/paths.local.yaml.")
    return isi[kunci]


def bawaan(kunci: str, *bagian: str) -> str | None:
    """Nilai bawaan argparse dari paths.local.yaml; None bila berkas atau kunci belum ada.

    Dipakai agar argumen eksplisit tetap menang dan skrip tetap jalan tanpa paths.local.yaml.
    """
    try:
        return str(jalur(kunci).joinpath(*bagian))
    except SystemExit:
        return None


def periksa_isi(args, *nama: str) -> None:
    """Berhenti dengan pesan bila argumen path masih kosong setelah bawaan dari paths.local.yaml."""
    kosong = ["--" + n.replace("_", "-") for n in nama if not getattr(args, n)]
    if kosong:
        raise SystemExit(f"Isi {', '.join(kosong)} atau lengkapi config/paths.local.yaml.")


def tulis_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
