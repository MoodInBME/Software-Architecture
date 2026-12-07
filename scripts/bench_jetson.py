"""Benchmark jalur cermin di Jetson: ms per tahap selama N detik sambil mencatat tegrastats.

Tahap per frame (kamera C920 lewat V4L2, atau frame sintetis dengan ``--sumber sintetis``):
  * ``deteksi``   YuNet, dijalankan tiap ``--tiap`` frame (di antaranya kotak dilacak);
  * ``landmark``  dlib 68 titik;
  * ``stgcn``     ST-GCN ONNX pada jendela 90 frame, tiap ``--geser`` frame;
  * ``stcrppg``   STC-rPPG ONNX pada klip 128 x 128 x 128, tiap ``--geser-rppg`` frame
                  (bobot acak; hanya waktu, karena model belum dilatih);
  * ``chrom``     CHROM pada rerata RGB pipi 10 detik terakhir, tiap 30 frame;
  * ``total``     waktu satu iterasi frame, termasuk tahap berkala yang jatuh di frame itu.

Penyedia ONNX Runtime dipilih otomatis (TensorRT, CUDA, lalu CPU) dan dicatat. Bila tersedia,
``tegrastats --interval 1000`` dijalankan paralel: RAM, suhu maksimum, dan daya VDD_IN.
Tidak ada frame yang disimpan; keluaran hanya JSON ringkasan.

    python3 scripts/bench_jetson.py --detik 300 --kamera /dev/video0 \\
        --dlib-model ~/models/shape_predictor_68_face_landmarks.dat \\
        --yunet-model ~/models/face_detection_yunet_2023mar.onnx \\
        --stgcn-onnx ~/moodin_runs/onnx/stgcn_b3_T90_lipatan0_fp32.onnx \\
        --stcrppg-onnx ~/moodin_runs/onnx/stcrppg_acak_fp16.onnx \\
        --keluaran ~/moodin_runs/jetson
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

TAHAP = ("deteksi", "landmark", "stgcn", "stcrppg", "chrom", "total")


# ---------------------------------------------------------------- tegrastats
_RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
_RE_SUHU = re.compile(r"([A-Za-z0-9_]+)@(-?[\d.]+)C")
_RE_DAYA = re.compile(r"VDD_IN (\d+)mW")


def urai_tegrastats(baris: str) -> dict:
    """Satu baris tegrastats ke {ram_mb, ram_total_mb, suhu_maks_c, daya_mw}; kunci hilang = None."""
    ram = _RE_RAM.search(baris)
    suhu = [float(v) for nama, v in _RE_SUHU.findall(baris) if float(v) > -200]
    daya = _RE_DAYA.search(baris)
    return {
        "ram_mb": int(ram.group(1)) if ram else None,
        "ram_total_mb": int(ram.group(2)) if ram else None,
        "suhu_maks_c": max(suhu) if suhu else None,
        "daya_mw": int(daya.group(1)) if daya else None,
    }


def ringkas_tegrastats(sampel: list[dict]) -> dict:
    def kolom(k):
        return [s[k] for s in sampel if s.get(k) is not None]

    ram, suhu, daya = kolom("ram_mb"), kolom("suhu_maks_c"), kolom("daya_mw")
    return {
        "n": len(sampel),
        "ram_maks_mb": max(ram) if ram else None,
        "ram_total_mb": sampel[0]["ram_total_mb"] if sampel else None,
        "suhu_maks_c": max(suhu) if suhu else None,
        "daya_rerata_mw": round(float(np.mean(daya)), 0) if daya else None,
        "daya_maks_mw": max(daya) if daya else None,
    }


class Tegrastats:
    def __init__(self):
        self.sampel: list[dict] = []
        self.p = None
        if shutil.which("tegrastats"):
            self.p = subprocess.Popen(
                ["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, text=True
            )
            threading.Thread(target=self._baca, daemon=True).start()

    def _baca(self):
        for baris in self.p.stdout:
            self.sampel.append(urai_tegrastats(baris))

    def henti(self) -> dict:
        if self.p is None:
            return {"tersedia": False}
        self.p.terminate()
        return {"tersedia": True, **ringkas_tegrastats(self.sampel)}


# ---------------------------------------------------------------- ringkasan waktu
def ringkas_ms(ms: list[float]) -> dict:
    if not ms:
        return {"n": 0}
    a = np.asarray(ms)
    return {
        "n": int(a.size),
        "median": round(float(np.median(a)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "rerata": round(float(a.mean()), 2),
    }


class Stopwatch:
    def __init__(self):
        self.ms = {k: [] for k in TAHAP}

    def ukur(self, tahap: str, f, *a):
        t = time.perf_counter()
        hasil = f(*a)
        self.ms[tahap].append(1000 * (time.perf_counter() - t))
        return hasil


def sesi_onnx(path: str | None):
    if not path:
        return None, None
    import onnxruntime as ort

    pilihan = [
        p
        for p in (
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        )
        if p in ort.get_available_providers()
    ]
    s = ort.InferenceSession(path, providers=pilihan)
    return s, s.get_providers()


def potong_wajah(rgb: np.ndarray, lm: np.ndarray, min_sisi: int = 8) -> np.ndarray | None:
    """Potongan wajah dari kotak landmark yang dijepit ke batas frame; None bila tidak layak.

    Landmark dlib bisa berada di luar frame atau NaN saat pelacak lepas; potongan kosong membuat
    ``cv2.resize`` gagal (``!ssize.empty()``), jadi frame seperti itu dilewati.
    """
    if lm is None or not np.isfinite(lm).all():
        return None
    h, w = rgb.shape[:2]
    x0, y0 = np.clip(np.floor(lm.min(axis=0)).astype(int), 0, [w, h])
    x1, y1 = np.clip(np.ceil(lm.max(axis=0)).astype(int), 0, [w, h])
    if x1 - x0 < min_sisi or y1 - y0 < min_sisi:
        return None
    return rgb[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--detik", type=float, default=300.0)
    ap.add_argument("--sumber", choices=("kamera", "sintetis"), default="kamera")
    ap.add_argument("--kamera", default="/dev/video0")
    ap.add_argument("--dlib-model")
    ap.add_argument("--yunet-model")
    ap.add_argument("--stgcn-onnx")
    ap.add_argument("--stcrppg-onnx")
    ap.add_argument("--tiap", type=int, default=10)
    ap.add_argument("--geser", type=int, default=15)
    ap.add_argument("--geser-rppg", type=int, default=64)
    ap.add_argument("--keluaran", required=True)
    args = ap.parse_args()

    import cv2

    from data.preprocessing.affect_windows import normalize_landmarks_seq
    from data.preprocessing.chrom import chrom
    from data.preprocessing.roi68 import rerata_rgb_roi68
    from scripts.validasi._umum import pastikan_di_luar_repo
    from scripts.validasi.waktu_landmark import Jalur, Pelacak

    folder = pastikan_di_luar_repo(args.keluaran)
    jalur = Jalur(args.dlib_model, args.yunet_model) if args.dlib_model else None
    sw = Stopwatch()
    if jalur is not None:
        deteksi = (
            (lambda fr: sw.ukur("deteksi", jalur.kotak_yunet, fr[0]))
            if jalur.yunet
            else (lambda fr: sw.ukur("deteksi", jalur.kotak_hog, fr[1]))
        )
        pelacak = Pelacak(
            deteksi,
            lambda fr, k: sw.ukur("landmark", jalur.bentuk, fr[1], k),
            args.tiap,
        )
    s_stgcn, prov_stgcn = sesi_onnx(args.stgcn_onnx)
    s_rppg, prov_rppg = sesi_onnx(args.stcrppg_onnx)
    cap = None
    if args.sumber == "kamera":
        cap = cv2.VideoCapture(args.kamera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if not cap.isOpened():
            raise SystemExit(f"Kamera {args.kamera} tidak bisa dibuka.")
    rng = np.random.default_rng(0)
    from layanan.inferensi import SumberWajahSimulasi

    sim = SumberWajahSimulasi() if args.sumber == "sintetis" else None
    lm_buf, rgb_buf, klip = deque(maxlen=90), deque(maxlen=300), deque(maxlen=128)
    teg = Tegrastats()
    mulai, n, n_wajah, n_lewat = time.monotonic(), 0, 0, 0
    try:
        while time.monotonic() - mulai < args.detik:
            t0 = time.perf_counter()
            if cap is not None:
                ok, bgr = cap.read()
                if not ok:
                    continue
            else:
                bgr = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if jalur is not None:
                lm = pelacak.langkah((bgr, rgb))[0]
            else:
                # Tanpa model dlib: landmark sintetis agar tahap model tetap terukur.
                lm = sim.frame(time.monotonic())[0] if sim is not None else None
            wajah = potong_wajah(rgb, lm) if lm is not None else None
            if wajah is None:
                n_lewat += 1  # frame tanpa wajah atau kotak di luar frame: dilewati, tidak diisi
            else:
                n_wajah += 1
                lm_buf.append(lm.astype(np.float32))
                rgb_buf.append(rerata_rgb_roi68(bgr, lm))
                wajah = cv2.resize(wajah, (128, 128))
                klip.append(wajah.transpose(2, 0, 1).astype(np.float32) / 255.0)
            n += 1
            if s_stgcn is not None and len(lm_buf) == 90 and n % args.geser == 0:
                x = (
                    normalize_landmarks_seq(np.stack(lm_buf))
                    .transpose(2, 0, 1)[None]
                    .astype(np.float32)
                )
                sw.ukur("stgcn", s_stgcn.run, None, {"masukan": x})
            if s_rppg is not None and len(klip) == 128 and n % args.geser_rppg == 0:
                x = np.stack(klip, axis=1)[None].astype(
                    np.float32
                )  # (1, 3, 128, 128, 128)
                sw.ukur("stcrppg", s_rppg.run, None, {"masukan": x})
            if len(rgb_buf) == 300 and n % 30 == 0:
                sw.ukur("chrom", chrom, np.stack(rgb_buf), 30.0)
            del bgr, rgb
            sw.ms["total"].append(1000 * (time.perf_counter() - t0))
    finally:
        daya = teg.henti()
        if cap is not None:
            cap.release()
    durasi = time.monotonic() - mulai
    lap = {
        "mesin": platform.machine(),
        "jetson": Path("/etc/nv_tegra_release").read_text().splitlines()[0][:80]
        if Path("/etc/nv_tegra_release").exists()
        else None,
        "sumber": args.sumber,
        "durasi_s": round(durasi, 1),
        "frame": n,
        "fps": round(n / durasi, 2) if durasi else 0.0,
        "proporsi_wajah": round(n_wajah / n, 3) if n else 0.0,
        "persen_frame_berwajah": round(100 * n_wajah / n, 1) if n else 0.0,
        "frame_dilewati_tanpa_wajah": n_lewat,
        "penyedia_onnx": {"stgcn": prov_stgcn, "stcrppg": prov_rppg},
        "ms": {k: ringkas_ms(v) for k, v in sw.ms.items()},
        "tegrastats": daya,
    }
    nama = folder / f"bench_jetson_{time.strftime('%Y%m%d_%H%M%S')}.json"
    nama.write_text(json.dumps(lap, indent=1), encoding="utf-8")
    print(json.dumps(lap, indent=1))


if __name__ == "__main__":
    main()
