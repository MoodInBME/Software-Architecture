"""Konversi berkas SCP-ECG Holter ke CSV dan deret IBI, tanpa antarmuka grafis.

Cara baca berkas mengikuti skrip konversi dari Calon Dosen Pembimbing 1 (bimbingan 8 Des
2026, aplikasi PyQt5; salinan asli disimpan di luar repo, ``_pribadi_bukan_repo``):

* tanda ``SCPECG`` harus ada di 30 byte pertama;
* interval sampel (mikrodetik) di byte 190-191, little-endian; fs = 1e6 / interval.
  Bila nol, skrip asli memakai 150 Hz tanpa pemberitahuan;
* sampel 12 bit mulai byte 196 sampai byte 9197: byte rendah, lalu 4 bit bawah byte tinggi.
  Artinya selalu paling banyak 4500 sampel per berkas, berapa pun panjang berkas;
* amplitudo mV = (nilai - median) x 10 / 2048.

Tambahan di versi ini:

1. **Validasi.** Untuk tiap berkas dicetak fs, jumlah sampel, dan durasi. Peringatan bila fs
   jatuh ke 150 Hz karena interval nol, bila berkas lebih panjang dari 9197 byte (sisa data
   tidak terbaca, rekaman terpotong di 4500 sampel), bila berkas lebih pendek (kurang dari
   4500 sampel), dan bila fs antarberkas berbeda (skrip asli merata-rata fs, sehingga
   timestamp bergeser). Offset tetap ini belum diperiksa terhadap header Section 6 SCP-ECG
   dan tidak menangani data terkompresi Huffman; pastikan dengan satu rekaman uji.
2. **Puncak R.** Sinyal difilter pita 5-20 Hz (Butterworth orde 2, zero-phase), puncak dicari
   dengan jarak minimum 0,25 detik dan prominence relatif, lalu posisinya diperhalus dengan
   interpolasi parabolik tiga titik. Pada 150 Hz satu sampel = 6,7 ms; tanpa interpolasi
   waktu puncak R terkuantisasi sebesar itu.
3. **IBI.** Selisih waktu puncak R dalam ms. IBI di luar 333-1500 ms ditandai tidak valid,
   tidak dibuang, agar penyaringan bisa disamakan dengan jalur rPPG di tahap analisis.
4. **Privasi.** CSV hanya memuat kode subjek, tanpa inisial, jenis kelamin, atau usia
   (skrip asli menulis ketiganya di setiap baris). Keluaran ditolak bila folder tujuan
   berada di dalam repo ini.

Sinkronisasi waktu: ``--mulai`` adalah jam mulai rekaman Holter, dicatat di awal sesi
bersama jam Jetson (lihat README.md di folder ini). Tanpa ``--mulai``, kolom waktu absolut
tidak ditulis.

    python -m scripts.ecg.scp_ke_csv D:/holter/P01/*.SCP --kode P01 \
        --mulai 2027-04-26T13:05:12 --keluaran D:/moodin_runs/primer/ecg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

TANDA = b"SCPECG"
POS_INTERVAL = 190
AWAL_DATA = 196
AKHIR_DATA = 173 + 9024  # 9197, sama dengan skrip asli
N_MAKS = (AKHIR_DATA - AWAL_DATA) // 2  # 4500
FS_CADANGAN = 150.0
SKALA_MV = 10.0 / 2048.0
IBI_MIN_MS, IBI_MAKS_MS = 333.0, 1500.0
AKAR_REPO = Path(__file__).resolve().parents[2]


@dataclass
class BerkasSCP:
    nama: str
    fs: float
    ecg_mv: np.ndarray
    peringatan: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(self.ecg_mv.size)

    @property
    def durasi_s(self) -> float:
        return self.n / self.fs


def baca_scp(data: bytes, nama: str = "<bytes>") -> BerkasSCP:
    """Urai isi satu berkas SCP-ECG dengan offset tetap skrip asli, plus peringatan."""
    if len(data) < 400:
        raise ValueError(f"{nama}: berkas terlalu kecil ({len(data)} byte)")
    if TANDA not in data[:30]:
        raise ValueError(f"{nama}: tanda SCPECG tidak ada di 30 byte pertama")
    peringatan = []
    interval_us = data[POS_INTERVAL] | (data[POS_INTERVAL + 1] << 8)
    if interval_us > 0:
        fs = round(1_000_000.0 / interval_us, 2)
    else:
        fs = FS_CADANGAN
        peringatan.append(
            f"interval sampel di byte {POS_INTERVAL}-{POS_INTERVAL + 1} bernilai 0; "
            f"fs dipakai {FS_CADANGAN:g} Hz (cadangan skrip asli), belum tentu benar"
        )
    tersedia = (len(data) - AWAL_DATA) // 2
    n = min(N_MAKS, tersedia)
    if tersedia > N_MAKS:
        peringatan.append(
            f"berkas {len(data)} byte, data dibaca hanya sampai byte {AKHIR_DATA} "
            f"({N_MAKS} sampel); {tersedia - N_MAKS} sampel sesudahnya tidak terbaca "
            "(rekaman terpotong atau format lain)"
        )
    elif n < N_MAKS:
        peringatan.append(f"hanya {n} sampel (kurang dari {N_MAKS})")
    raw = np.frombuffer(data, dtype=np.uint8, count=2 * n, offset=AWAL_DATA)
    nilai = raw[0::2].astype(np.int32) | ((raw[1::2].astype(np.int32) & 0x0F) << 8)
    ecg = (nilai - np.median(nilai)) * SKALA_MV
    return BerkasSCP(nama, float(fs), ecg.astype(np.float64), peringatan)


def urutkan_berkas(paths) -> list[Path]:
    """Urut menurut angka di nama berkas, sama dengan skrip asli."""

    def kunci(p: Path):
        d = "".join(re.findall(r"\d", p.name))
        return (int(d) if d else 0, p.name)

    return sorted((Path(p) for p in paths), key=kunci)


def gabung(berkas: list[BerkasSCP]) -> tuple[np.ndarray, float, list[str]]:
    """Sambung berkas berurutan. fs harus sama; skrip asli merata-rata fs yang berbeda."""
    fs = {b.fs for b in berkas}
    if len(fs) > 1:
        raise ValueError(
            f"fs antarberkas berbeda {sorted(fs)}; tidak disambung (skrip asli merata-rata "
            "fs sehingga timestamp bergeser). Periksa berkas satu per satu."
        )
    per = [f"{b.nama}: {p}" for b in berkas for p in b.peringatan]
    return np.concatenate([b.ecg_mv for b in berkas]), berkas[0].fs, per


def puncak_r(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Waktu puncak R (detik) dengan interpolasi parabolik tiga titik."""
    from scipy.signal import butter, find_peaks, sosfiltfilt

    x = np.asarray(ecg, np.float64)
    atas = min(20.0, 0.45 * fs)
    y = sosfiltfilt(butter(2, [5.0, atas], btype="band", fs=fs, output="sos"), x)
    # Polaritas: kompleks QRS bisa terbalik pada sadapan tertentu.
    if abs(np.percentile(y, 0.5)) > abs(np.percentile(y, 99.5)):
        y = -y
    p, _ = find_peaks(
        y,
        distance=max(1, int(round(0.25 * fs))),
        prominence=0.35 * (np.percentile(y, 99) - np.median(y)),
    )
    p = p[(p > 0) & (p < y.size - 1)]
    a, b, c = y[p - 1], y[p], y[p + 1]
    pembagi = a - 2 * b + c
    geser = np.where(np.abs(pembagi) > 1e-12, 0.5 * (a - c) / pembagi, 0.0)
    return (p + np.clip(geser, -0.5, 0.5)) / fs


def ibi_dari_r(t_r: np.ndarray) -> dict[str, np.ndarray]:
    ibi = np.diff(t_r) * 1000.0
    return {
        "t_r_s": t_r[1:],
        "ibi_ms": ibi,
        "valid": (ibi >= IBI_MIN_MS) & (ibi <= IBI_MAKS_MS),
    }


def _di_dalam_repo(p: Path) -> bool:
    try:
        p.resolve().relative_to(AKAR_REPO)
        return True
    except ValueError:
        return False


def tulis(
    keluaran: Path, kode: str, ecg, fs, ibi, mulai: datetime | None, ringkas: dict
):
    import csv

    keluaran.mkdir(parents=True, exist_ok=True)
    t = np.arange(ecg.size) / fs
    with open(keluaran / f"ecg_{kode}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["kode_subjek", "sample_index", "time_s"]
            + (["timestamp"] if mulai else [])
            + ["ecg_mv"]
        )
        for i, (ti, v) in enumerate(zip(t, ecg)):
            baris = [kode, i, f"{ti:.6f}"]
            if mulai:
                baris.append(
                    (mulai + timedelta(seconds=float(ti))).isoformat(
                        timespec="milliseconds"
                    )
                )
            w.writerow(baris + [f"{v:.5f}"])
    with open(keluaran / f"ibi_{kode}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["kode_subjek", "t_r_s"]
            + (["timestamp"] if mulai else [])
            + ["ibi_ms", "valid"]
        )
        for ti, v, ok in zip(ibi["t_r_s"], ibi["ibi_ms"], ibi["valid"]):
            baris = [kode, f"{ti:.6f}"]
            if mulai:
                baris.append(
                    (mulai + timedelta(seconds=float(ti))).isoformat(
                        timespec="milliseconds"
                    )
                )
            w.writerow(baris + [f"{v:.2f}", int(ok)])
    (keluaran / f"ringkasan_{kode}.json").write_text(
        json.dumps(ringkas, indent=1), encoding="utf-8"
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "berkas",
        nargs="+",
        type=Path,
        help="berkas .SCP satu sesi (diurutkan menurut angka di nama)",
    )
    ap.add_argument("--kode", required=True, help="kode subjek pseudonim, misalnya P01")
    ap.add_argument(
        "--keluaran", type=Path, required=True, help="folder lokal, di luar repo"
    )
    ap.add_argument(
        "--mulai",
        help="jam mulai rekaman Holter, ISO 8601, misalnya 2027-04-26T13:05:12",
    )
    ap.add_argument(
        "--hanya-cek",
        action="store_true",
        help="cetak validasi saja, tanpa menulis berkas",
    )
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,15}", a.kode):
        ap.error(
            "--kode hanya huruf, angka, _ atau -, maksimal 15 karakter (pseudonim, bukan nama)"
        )
    if not a.hanya_cek and _di_dalam_repo(a.keluaran):
        ap.error(
            f"--keluaran {a.keluaran} berada di dalam repo; data ECG peserta tidak boleh masuk repo"
        )
    mulai = datetime.fromisoformat(a.mulai) if a.mulai else None
    berkas = [baca_scp(p.read_bytes(), p.name) for p in urutkan_berkas(a.berkas)]
    for b in berkas:
        print(f"{b.nama}: fs {b.fs:g} Hz, {b.n} sampel, {b.durasi_s:.2f} s")
        for p in b.peringatan:
            print(f"  PERINGATAN: {p}")
    ecg, fs, peringatan = gabung(berkas)
    t_r = puncak_r(ecg, fs)
    ibi = ibi_dari_r(t_r)
    ringkas = {
        "kode_subjek": a.kode,
        "fs_hz": fs,
        "n_sampel": int(ecg.size),
        "durasi_s": round(ecg.size / fs, 3),
        "n_berkas": len(berkas),
        "berkas": [{"nama": b.nama, "fs_hz": b.fs, "n_sampel": b.n} for b in berkas],
        "peringatan": peringatan,
        "n_puncak_r": int(t_r.size),
        "n_ibi": int(ibi["ibi_ms"].size),
        "proporsi_ibi_valid": float(ibi["valid"].mean()) if ibi["valid"].size else 0.0,
        "hr_mean_bpm": float(60000.0 / ibi["ibi_ms"][ibi["valid"]].mean())
        if ibi["valid"].any()
        else None,
        "mulai": a.mulai,
    }
    print(
        f"Total: fs {fs:g} Hz, {ecg.size} sampel, {ecg.size / fs:.1f} s, {t_r.size} puncak R, "
        f"IBI valid {ringkas['proporsi_ibi_valid']:.1%}"
    )
    if not a.hanya_cek:
        tulis(a.keluaran, a.kode, ecg, fs, ibi, mulai, ringkas)
        print(f"Ditulis ke {a.keluaran}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
