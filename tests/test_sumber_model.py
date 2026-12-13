"""Tabel docs/sumber-model.md sama dengan scripts/cek_model.py, dan cek SHA-256 bekerja."""

import re
from pathlib import Path

from scripts import cek_model

AKAR = Path(__file__).resolve().parents[1]


def test_tabel_dokumen_sama_dengan_kode():
    teks = (AKAR / "docs" / "sumber-model.md").read_text(encoding="utf-8")
    pola = r"^\|\s*`([^`]+)`\s*\|.*\|\s*(\d+)\s*\|\s*`([0-9a-f]{64})`\s*\|$"
    baris = re.findall(pola, teks, re.M)
    assert {n: (int(u), h) for n, u, h in baris} == cek_model.MODEL


def test_cek_model_menolak_berkas_palsu(tmp_path, capsys):
    palsu = tmp_path / "face_detection_yunet_2022mar.onnx"
    palsu.write_bytes(b"\x00" * 345478)
    assert cek_model.main([str(palsu)]) == 1
    assert "berbeda dengan sumber resmi" in capsys.readouterr().out
    asing = tmp_path / "yunet_hf.onnx"
    asing.write_bytes(b"x")
    assert cek_model.main([str(asing)]) == 1
