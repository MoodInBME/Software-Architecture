"""Uji dua kamera bersamaan di Jetson: FPS tiap kamera dan beban CPU saat gestur dan landmark jalan.

Kamera:
  * C920 USB lewat V4L2 (``--c920 /dev/video0``), 640x480, MJPG atau YUYV (``--c920-format``).
  * IMX219 CSI lewat GStreamer ``nvarguscamerasrc sensor-id=N`` (``--sensor-id 0`` atau ``1``).
    Mode sensor dipilih dengan ``--imx219-mode``:
      - ``1640x1232@30`` (bawaan): binning 2x2 tanpa crop, bidang pandang penuh lensa 120 derajat;
      - ``1280x720@60``: laju lebih tinggi untuk gestur, tetapi bidang pandang terpotong (crop).
    Frame diskalakan di nvvidconv ke ``--imx219-lebar`` (bawaan 640) dengan rasio aspek mode
    sensor, jadi 640x480 untuk 1640x1232 dan 640x360 untuk 1280x720. Daftar mode dari driver
    perlu dicek sekali di Jetson (log ``GST_ARGUS: ... FrameRate`` saat pipa dibuka); bila mode
    yang diminta tidak ada, Argus memilih mode terdekat dan FPS terukur akan berbeda.

Setiap kamera dibaca utasnya sendiri; hanya frame terakhir yang dipegang di memori, tidak ada
frame yang disimpan (ADR-14). Pemrosesan berjalan di utas lain dan selalu mengambil frame
terbaru, sehingga FPS tangkap dan FPS proses terukur terpisah.

Tahap yang dijalankan berurutan, masing-masing ``--detik`` detik:
  1. ``kamera``      dua kamera saja;
  2. ``gestur``      + MediaPipe Hands pada kamera ``--gestur-dari``;
  3. ``landmark``    + YuNet dan shape_predictor_68 dlib (mode lacak) pada ``--wajah-dari``;
  4. ``keduanya``    gestur dan landmark bersamaan.

Beban CPU dihitung dari selisih /proc/stat (seluruh sistem dan per inti) dan dari waktu CPU
proses ini. Bila tersedia, beban GPU dari sysfs dan suhu dari /sys/class/thermal ikut dicatat.

    python3 scripts/uji_kamera_ganda.py --c920 /dev/video0 --sensor-id 0 --imx219-mode 1640x1232@30 --detik 30 \\
        --dlib-model ~/models/shape_predictor_68_face_landmarks.dat \\
        --yunet-model ~/models/face_detection_yunet_2023mar.onnx \\
        --keluaran ~/hasil_uji/kamera_ganda

Keluaran: ``<keluaran>/kamera_ganda.json``. Simpan di luar repo.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from layanan.gestur import pipa_csi  # noqa: E402

TAHAP = ("kamera", "gestur", "landmark", "keduanya")
# Mode sensor IMX219 yang diuji: (lebar, tinggi, fps). Nilai mengikuti tabel mode driver
# Jetson untuk IMX219; dicocokkan ulang dengan log GST_ARGUS di perangkat.
MODE_IMX219 = {"1640x1232@30": (1640, 1232, 30), "1280x720@60": (1280, 720, 60)}
JALUR_GPU = (
    "/sys/devices/platform/gpu.0/load",
    "/sys/devices/gpu.0/load",
    "/sys/devices/platform/17000000.gpu/load",
)


# ---------------------------------------------------------------- beban CPU
def baca_proc_stat(teks: str) -> dict[str, tuple[int, int]]:
    """{'cpu': (sibuk, total), 'cpu0': ...} dari isi /proc/stat; iowait dihitung menganggur."""
    out = {}
    for baris in teks.splitlines():
        if not baris.startswith("cpu"):
            continue
        nama, *angka = baris.split()
        v = [int(x) for x in angka[:8]]
        v += [0] * (8 - len(v))
        user, nice, system, idle, iowait, irq, softirq, steal = v
        diam = idle + iowait
        total = user + nice + system + idle + iowait + irq + softirq + steal
        out[nama] = (total - diam, total)
    return out


def persen_sibuk(a: dict, b: dict) -> dict[str, float]:
    hasil = {}
    for k in b:
        if k in a:
            ds, dt = b[k][0] - a[k][0], b[k][1] - a[k][1]
            hasil[k] = round(100.0 * ds / dt, 1) if dt > 0 else 0.0
    return hasil


def _baca(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def beban_gpu() -> float | None:
    for p in JALUR_GPU:
        t = _baca(p)
        if t and t.strip().isdigit():
            return int(t.strip()) / 10.0  # sysfs Jetson dalam per mil
    return None


def suhu_maks_c() -> float | None:
    nilai = []
    for z in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        t = _baca(str(z))
        if t and t.strip().lstrip("-").isdigit():
            nilai.append(int(t.strip()) / 1000.0)
    return max(nilai) if nilai else None


class PemantauBeban:
    """Sampel tiap detik: persen sibuk sistem dan per inti, CPU proses, GPU, suhu."""

    def __init__(self, selang_s: float = 1.0):
        self.selang = selang_s
        self.sampel: list[dict] = []
        self._henti = threading.Event()
        self._utas = threading.Thread(target=self._jalan, daemon=True)

    def _jalan(self):
        a = baca_proc_stat(_baca("/proc/stat") or "")
        p0, t0 = time.process_time(), time.monotonic()
        while not self._henti.wait(self.selang):
            b = baca_proc_stat(_baca("/proc/stat") or "")
            p1, t1 = time.process_time(), time.monotonic()
            per = persen_sibuk(a, b)
            self.sampel.append(
                {
                    "sistem": per.get("cpu"),
                    "per_inti": [per[k] for k in sorted(per) if k != "cpu"],
                    # Satu inti penuh = 100; proses multi-utas bisa melewati 100.
                    "proses": round(100.0 * (p1 - p0) / (t1 - t0), 1),
                    "gpu": beban_gpu(),
                    "suhu_c": suhu_maks_c(),
                }
            )
            a, p0, t0 = b, p1, t1

    def mulai(self):
        self._utas.start()

    def henti(self) -> dict:
        self._henti.set()
        self._utas.join()
        return ringkas_beban(self.sampel)


def _rerata(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else None


def ringkas_beban(sampel: list[dict]) -> dict:
    if not sampel:
        return {"n": 0}
    n_inti = max(len(s["per_inti"]) for s in sampel)
    return {
        "n": len(sampel),
        "cpu_sistem_rerata": _rerata([s["sistem"] for s in sampel]),
        "cpu_sistem_maks": max((s["sistem"] or 0) for s in sampel),
        "cpu_proses_rerata": _rerata([s["proses"] for s in sampel]),
        "per_inti_rerata": [
            _rerata([s["per_inti"][i] for s in sampel if i < len(s["per_inti"])])
            for i in range(n_inti)
        ],
        "gpu_rerata": _rerata([s["gpu"] for s in sampel]),
        "suhu_maks_c": max(
            (s["suhu_c"] for s in sampel if s["suhu_c"] is not None), default=None
        ),
    }


# ---------------------------------------------------------------- kamera
@dataclass
class StatistikLaju:
    t: list[float] = field(default_factory=list)

    def catat(self, waktu: float):
        self.t.append(waktu)

    def ringkas(self, durasi: float) -> dict:
        n = len(self.t)
        if n < 2:
            return {"n": n, "fps": round(n / durasi, 2) if durasi else 0.0}
        sela = sorted(b - a for a, b in zip(self.t, self.t[1:]))
        return {
            "n": n,
            "fps": round(n / durasi, 2),
            "sela_median_ms": round(1000 * sela[len(sela) // 2], 2),
            "sela_p95_ms": round(1000 * sela[int(0.95 * (len(sela) - 1))], 2),
        }


class Kamera:
    """Utas penangkap: hanya frame terakhir yang dipegang."""

    def __init__(self, nama: str, cap):
        self.nama, self.cap = nama, cap
        self.laju = StatistikLaju()
        self.gagal = 0
        self._frame = None
        self._seq = 0
        self._kunci = threading.Lock()
        self._henti = threading.Event()
        self._utas = threading.Thread(target=self._jalan, daemon=True)

    def _jalan(self):
        while not self._henti.is_set():
            ok, f = self.cap.read()
            if not ok or f is None:
                self.gagal += 1
                time.sleep(0.01)
                continue
            self.laju.catat(time.perf_counter())
            with self._kunci:
                self._frame, self._seq = f, self._seq + 1

    def terbaru(self):
        with self._kunci:
            return self._seq, self._frame

    def mulai(self):
        self._utas.start()

    def henti(self):
        self._henti.set()
        self._utas.join(timeout=2)
        self.cap.release()
        with self._kunci:
            self._frame = None


def buka_c920(dev: str, lebar: int, tinggi: int, fps: int, fmt: str):
    import cv2

    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise SystemExit(
            f"C920 di {dev} tidak bisa dibuka. Periksa v4l2-ctl --list-devices."
        )
    return cap


def ukuran_keluaran(mode: str, lebar_keluaran: int) -> tuple[int, int]:
    """(lebar, tinggi) keluaran nvvidconv dengan rasio aspek mode sensor, tinggi dibulatkan genap."""
    w, h, _ = MODE_IMX219[mode]
    tinggi = int(round(lebar_keluaran * h / w / 2.0)) * 2
    return lebar_keluaran, tinggi


def buka_imx219(sensor_id: int, mode: str, lebar_keluaran: int):
    import cv2

    w, h, fps = MODE_IMX219[mode]
    pipa = pipa_csi(sensor_id, w, h, fps, keluaran=ukuran_keluaran(mode, lebar_keluaran))
    cap = cv2.VideoCapture(pipa, cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise SystemExit(
            f"IMX219 sensor-id={sensor_id} tidak bisa dibuka. Coba sensor-id lain, dan pastikan "
            "OpenCV dibangun dengan GStreamer (cv2.getBuildInformation())."
        )
    return cap


# ---------------------------------------------------------------- pemrosesan
class Pemroses:
    """Utas yang memproses frame terbaru satu kamera dengan satu fungsi; mencatat FPS dan latensi."""

    def __init__(self, nama: str, kamera: Kamera, fungsi):
        self.nama, self.kamera, self.fungsi = nama, kamera, fungsi
        self.laju = StatistikLaju()
        self.ms: list[float] = []
        self._henti = threading.Event()
        self._utas = threading.Thread(target=self._jalan, daemon=True)

    def _jalan(self):
        terakhir = 0
        while not self._henti.is_set():
            seq, f = self.kamera.terbaru()
            if f is None or seq == terakhir:
                time.sleep(0.002)
                continue
            terakhir = seq
            a = time.perf_counter()
            self.fungsi(f)
            self.ms.append(1000 * (time.perf_counter() - a))
            self.laju.catat(time.perf_counter())
            del f

    def mulai(self):
        self._utas.start()

    def henti(self, durasi: float) -> dict:
        self._henti.set()
        self._utas.join(timeout=5)
        r = self.laju.ringkas(durasi)
        if self.ms:
            ms = sorted(self.ms)
            r.update(
                {
                    "proses_median_ms": round(ms[len(ms) // 2], 2),
                    "proses_p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 2),
                }
            )
        r["kamera"] = self.kamera.nama
        return r


def fungsi_gestur():
    import cv2

    from interaction.hand_tracker import PelacakTangan

    p = PelacakTangan()
    return lambda bgr: p.proses(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def fungsi_landmark(dlib_model: str, yunet_model: str | None, tiap: int):
    import cv2

    from scripts.validasi.waktu_landmark import LEBAR, TINGGI, Jalur, Pelacak

    jalur = Jalur(dlib_model, yunet_model)
    # Pelacak meneruskan "frame" apa adanya ke fungsi tersuntik; di sini frame = (bgr, rgb)
    # agar konversi warna cukup sekali per frame.
    if jalur.yunet is not None:
        deteksi = lambda fr: jalur.kotak_yunet(fr[0])  # noqa: E731
    else:
        deteksi = lambda fr: jalur.kotak_hog(fr[1])  # noqa: E731
    pelacak = Pelacak(deteksi, lambda fr, k: jalur.bentuk(fr[1], k), tiap)

    def proses(bgr):
        kecil = cv2.resize(bgr, (LEBAR, TINGGI))
        return pelacak.langkah((kecil, cv2.cvtColor(kecil, cv2.COLOR_BGR2RGB)))

    return proses


def info_perangkat() -> dict:
    tegra = _baca("/etc/nv_tegra_release")
    try:
        import cv2

        gst = "GStreamer:                   YES" in cv2.getBuildInformation()
        versi_cv = cv2.__version__
    except ImportError:
        gst, versi_cv = None, None
    return {
        "mesin": platform.machine(),
        "jetson": tegra.splitlines()[0][:80] if tegra else None,
        "n_inti": os.cpu_count(),
        "opencv": versi_cv,
        "opencv_gstreamer": gst,
    }


def jalankan_tahap(tahap: str, kamera: dict[str, Kamera], args) -> dict:
    pemroses = []
    if tahap in ("gestur", "keduanya"):
        pemroses.append(Pemroses("gestur", kamera[args.gestur_dari], fungsi_gestur()))
    if tahap in ("landmark", "keduanya"):
        pemroses.append(
            Pemroses(
                "landmark",
                kamera[args.wajah_dari],
                fungsi_landmark(args.dlib_model, args.yunet_model, args.tiap),
            )
        )
    awal = {k: len(v.laju.t) for k, v in kamera.items()}
    pantau = PemantauBeban()
    pantau.mulai()
    for p in pemroses:
        p.mulai()
    t0 = time.monotonic()
    time.sleep(args.detik)
    durasi = time.monotonic() - t0
    hasil = {"tahap": tahap, "durasi_s": round(durasi, 1)}
    hasil["proses"] = {p.nama: p.henti(durasi) for p in pemroses}
    hasil["beban"] = pantau.henti()
    hasil["kamera"] = {
        k: StatistikLaju(v.laju.t[awal[k] :]).ringkas(durasi) | {"gagal_baca": v.gagal}
        for k, v in kamera.items()
    }
    return hasil


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--c920", default="/dev/video0")
    ap.add_argument("--c920-format", default="MJPG", choices=("MJPG", "YUYV"))
    ap.add_argument("--sensor-id", type=int, default=0, choices=(0, 1))
    ap.add_argument("--imx219-mode", choices=tuple(MODE_IMX219), default="1640x1232@30")
    ap.add_argument("--imx219-lebar", type=int, default=640, help="lebar frame IMX219 untuk diproses")
    # Tiga argumen berikut hanya untuk C920; IMX219 memakai --imx219-mode.
    ap.add_argument("--lebar", type=int, default=640)
    ap.add_argument("--tinggi", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--detik", type=float, default=30.0)
    ap.add_argument("--tahap", nargs="+", choices=TAHAP, default=list(TAHAP))
    ap.add_argument("--gestur-dari", choices=("c920", "imx219"), default="imx219")
    ap.add_argument("--wajah-dari", choices=("c920", "imx219"), default="c920")
    ap.add_argument("--dlib-model", help="wajib untuk tahap landmark dan keduanya")
    ap.add_argument("--yunet-model")
    ap.add_argument(
        "--tiap", type=int, default=10, help="landmark: deteksi ulang tiap N frame"
    )
    ap.add_argument("--keluaran", required=True)
    args = ap.parse_args()
    if any(t in ("landmark", "keduanya") for t in args.tahap) and not args.dlib_model:
        raise SystemExit("Tahap landmark butuh --dlib-model.")
    from scripts.validasi._umum import pastikan_di_luar_repo, tulis_json

    folder = pastikan_di_luar_repo(args.keluaran)
    kamera = {
        "c920": Kamera(
            "c920",
            buka_c920(args.c920, args.lebar, args.tinggi, args.fps, args.c920_format),
        ),
        "imx219": Kamera(
            "imx219", buka_imx219(args.sensor_id, args.imx219_mode, args.imx219_lebar)
        ),
    }
    lap = {"perangkat": info_perangkat(), "setelan": vars(args), "tahap": []}
    for k in kamera.values():
        k.mulai()
    time.sleep(2.0)  # beri waktu auto-exposure dan antrean GStreamer stabil
    try:
        for t in args.tahap:
            r = jalankan_tahap(t, kamera, args)
            lap["tahap"].append(r)
            print(
                json.dumps(
                    {
                        "tahap": t,
                        "kamera": r["kamera"],
                        "proses": r["proses"],
                        "cpu": r["beban"].get("cpu_sistem_rerata"),
                    }
                )
            )
    finally:
        for k in kamera.values():
            k.henti()
        tulis_json(folder / "kamera_ganda.json", lap)


if __name__ == "__main__":
    main()
