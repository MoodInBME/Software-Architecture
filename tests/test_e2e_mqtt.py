"""Ujung ke ujung dengan mosquitto lokal; dilewati bila mosquitto tidak ada di PATH."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("paho.mqtt")


@pytest.mark.skipif(shutil.which("mosquitto") is None, reason="mosquitto tidak ada di PATH")
def test_putar_ulang_urutan_rekaman():
    repo = Path(__file__).resolve().parents[1]
    r = subprocess.run(
        [sys.executable, "scripts/e2e_putar_ulang.py", "--durasi", "5"],
        cwd=repo, capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert '"gagal": []' in r.stdout
