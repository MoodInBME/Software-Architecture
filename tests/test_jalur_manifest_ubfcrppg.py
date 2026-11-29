"""Konfigurasi jalur data, manifest_data, dan pembaca UBFC-rPPG (T1 sesi 11)."""

import json

import numpy as np
import pytest

from data.loaders import ubfc_rppg as R
from scripts import manifest_data as M
from scripts.validasi import _umum as U
from scripts.validasi.v3b_chrom_ubfcrppg import hr_jendela, ringkas


def test_baca_jalur_dan_galat(tmp_path):
    berkas = tmp_path / "paths.local.yaml"
    with pytest.raises(SystemExit, match="paths.example.yaml"):
        U.baca_jalur(berkas)
    berkas.write_text("afew_va: D:/AFEW-VA\nruns: D:/moodin_runs\n")
    assert U.jalur("afew_va", berkas).as_posix() == "D:/AFEW-VA"
    with pytest.raises(SystemExit, match="belum diisi"):
        U.jalur("ubfc_phys", berkas)
    with pytest.raises(KeyError):
        U.jalur("kaggle", berkas)
    berkas.write_text("data_lain: X\n")
    with pytest.raises(SystemExit, match="tidak dikenal"):
        U.baca_jalur(berkas)


def test_contoh_paths_memuat_semua_kunci():
    import yaml

    isi = yaml.safe_load(
        (U.REPO / "config" / "paths.example.yaml").read_text(encoding="utf-8")
    )
    assert set(isi) == set(U.KUNCI_JALUR)


def test_hash_penuh_dan_sidik(tmp_path):
    kecil = tmp_path / "a.png"
    kecil.write_bytes(b"x" * 100)
    besar = tmp_path / "v.avi"
    besar.write_bytes(b"a" * (3 * M.SATU_MB))
    assert M.hash_berkas(kecil, M.SATU_MB)[1] == "penuh"
    h1, jenis = M.hash_berkas(besar, M.SATU_MB)
    assert jenis == "sidik"
    besar.write_bytes(b"a" * (3 * M.SATU_MB + 1))  # ukuran berbeda, sidik berbeda
    assert M.hash_berkas(besar, M.SATU_MB)[0] != h1


def test_duplikat_lintas_folder_terdeteksi(tmp_path):
    uji = tmp_path / "300w" / "01_Indoor"
    salinan = tmp_path / "300w_latih"
    for d in (uji, salinan):
        d.mkdir(parents=True)
    (uji / "indoor_001.png").write_bytes(b"c" * 2048)
    (salinan / "indoor_001.png").write_bytes(b"c" * 2048)
    (salinan / "lain.png").write_bytes(b"d" * 2048)
    (uji / "kecil.txt").write_bytes(b"1")
    (salinan / "kecil.txt").write_bytes(b"1")  # di bawah min_bytes, diabaikan
    baris = M.pindai("w300", tmp_path / "300w", 1 << 20) + M.pindai(
        "tambahan:300w_latih", salinan, 1 << 20
    )
    dup = M.cari_duplikat(baris, min_bytes=1024)
    assert dup["n_kelompok_lintas"] == 1 and dup["n_berkas_lintas"] == 2
    assert dup["pasangan_dataset"] == {"tambahan:300w_latih <-> w300": 1}
    r = M.ringkas_dataset(
        "w300", tmp_path / "300w", M.pindai("w300", tmp_path / "300w", 1 << 20)
    )
    assert r["n_berkas"] == 2 and r["per_ekstensi"] == {".png": 1, ".txt": 1}


def test_ground_truth_ubfc_rppg(tmp_path):
    t = np.arange(0, 60, 1 / 30)
    ppg = np.sin(2 * np.pi * 1.2 * t)
    hr = np.full_like(t, 72.0)
    d = tmp_path / "subject3"
    d.mkdir()
    (d / "vid.avi").write_bytes(b"")
    (d / "ground_truth.txt").write_text(
        "\n".join(" ".join(f"{v:.6e}" for v in a) for a in (ppg, hr, t))
    )
    (tmp_path / "subject10").mkdir()  # tanpa berkas, dilewati
    daftar = R.daftar_subjek(tmp_path)
    assert [n for n, _, _ in daftar] == ["subject3"]
    a = R.baca_ground_truth(d / "ground_truth.txt")
    assert abs(a.fs - 30.0) < 1e-3 and a.ppg.shape == t.shape
    (d / "ground_truth.txt").write_text("1 2 3\n4 5\n6 7 8\n")
    with pytest.raises(ValueError, match="panjang baris"):
        R.baca_ground_truth(d / "ground_truth.txt")


def test_hr_jendela_sinyal_sama_galat_kecil():
    fs = 30.0
    t = np.arange(0, 95, 1 / fs)
    s = np.sin(2 * np.pi * 1.25 * t)  # 75 bpm
    baris = hr_jendela(s, fs, s, fs, 30.0)
    assert len(baris) == 3
    r = ringkas(baris)
    assert r["mae_bpm"] < 1.0 and abs(baris[0]["hr_acuan"] - 75.0) < 1.0
    assert ringkas([]) == {"n_jendela": 0}
    json.dumps(r)
