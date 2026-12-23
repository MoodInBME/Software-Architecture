"""Layanan gestur: kamera -> MediaPipe Hands -> MesinGestur -> moodin/gesture/event.

Sumber kamera dipilih dengan ``--kamera``:
  * ``webcam:N``  kamera USB atau bawaan laptop lewat OpenCV (indeks N);
  * ``csi:N``     IMX219 di Jetson lewat GStreamer ``nvarguscamerasrc sensor-id=N``;
  * ``sim``       tanpa kamera dan tanpa MediaPipe: titik sendi sintetis memutar skenario
                  tunjuk, cubit, telapak ditahan, lalu tangan hilang.

Frame dan titik sendi hanya ada di memori selama satu iterasi (ADR-14); yang diterbitkan hanya
posisi kursor dan jenis peristiwa. Layanan mendengarkan ``moodin/ui/command``: ``start_session``
dan ``show_capture`` menyalakan fase ukur (gestur diam), perintah lain mematikannya.

Bawaan ``--kamera`` adalah ``sim`` (laptop tidak gagal tanpa argumen), atau nilai variabel
lingkungan ``MOODIN_GESTUR_KAMERA``. Jetson memberi ``csi:0`` (IMX219-120) lewat
``scripts/jalan_jetson.sh``. ``--mode-dokumentasi`` (ditambah ``MOODIN_MODE_DOKUMENTASI=1``)
menampilkan pratinjau dengan 21 titik tangan untuk tangkapan layar peneliti; frame tetap tidak
disimpan (``layanan/dokumentasi.py``, adendum ADR-14).

Area aktif (ROI) kamera dipetakan ke seluruh layar. ROI dibaca dari ``--area x0,x1,y0,y1``,
atau dari berkas JSON ``--berkas-area`` (bawaan: variabel lingkungan ``MOODIN_GESTUR_AREA``).
Kalibrasi: ``--kalibrasi-area 15`` merekam posisi pangkal telunjuk selama 15 detik saat
pengguna menggerakkan tangan ke empat sudut jangkauan nyamannya, lalu menulis ROI ke
``--berkas-area``. Yang ditulis hanya empat angka batas; frame tidak disimpan.

    python -m layanan.gestur --kamera sim --tanpa-broker --detik 8
    python -m layanan.gestur --kamera webcam:0
    python3 -m layanan.gestur --kamera csi:0 --lebar 1280 --tinggi 720
    python3 -m layanan.gestur --kamera csi:0 --kalibrasi-area 15 --berkas-area ~/moodin_data/area_gestur.json
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass

import numpy as np

from communication import topics
from communication.contracts import UiCommand
from interaction import tangan_sintetis as ts
from interaction.gesture_features import posisi_kursor
from interaction.gesture_state import (
    MesinGestur,
    PenomorPeristiwa,
    SetelanGestur,
    kalibrasi_area,
    muat_area,
    simpan_area,
)
from layanan._umum import Penerbit, buat_penerbit, log, tambah_argumen_broker

NAMA = "moodin-sw-gestur"
ENV_KAMERA = "MOODIN_GESTUR_KAMERA"
ENV_AREA = "MOODIN_GESTUR_AREA"
PERINTAH_FASE_UKUR = {"start_session", "show_capture"}


def pipa_csi(
    sensor_id: int,
    lebar: int,
    tinggi: int,
    fps: int,
    keluaran: tuple[int, int] | None = None,
) -> str:
    """Pipa GStreamer IMX219 ke appsink BGR; flip-method 0 karena pencerminan diurus MesinGestur.

    ``lebar`` x ``tinggi`` @ ``fps`` adalah caps NVMM yang diminta dari Argus, sehingga Argus
    memilih mode sensor terdekat. ``keluaran`` (lebar, tinggi) menskalakan frame di nvvidconv
    (GPU/VIC) sebelum masuk ke CPU; None = ukuran sama dengan caps sensor.
    """
    skala = "" if keluaran is None else f",width={keluaran[0]},height={keluaran[1]}"
    return (
        f"nvarguscamerasrc sensor-id={sensor_id} ! "
        f"video/x-raw(memory:NVMM),width={lebar},height={tinggi},framerate={fps}/1 ! "
        f"nvvidconv flip-method=0 ! video/x-raw,format=BGRx{skala} ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1"
    )


@dataclass
class SpesKamera:
    jenis: str  # webcam | csi | sim
    indeks: int = 0


def urai_kamera(teks: str) -> SpesKamera:
    if teks == "sim":
        return SpesKamera("sim")
    jenis, _, nomor = teks.partition(":")
    if jenis not in ("webcam", "csi") or not nomor.isdigit():
        raise SystemExit(f"--kamera {teks!r}: pakai webcam:N, csi:N, atau sim.")
    return SpesKamera(jenis, int(nomor))


# Kamera wajah (layanan inferensi): C920 dibuka tanpa kompresi. MJPG menambah artefak blok
# 8x8 dan kuantisasi warna yang ikut masuk ke rerata RGB pipi, sehingga sinyal pulsa rPPG
# tercemar. YUYV 640x480 30 FPS tersedia di C920 (cek: v4l2-ctl -d /dev/videoN --list-formats-ext).
FOURCC_WAJAH = "YUYV"


def fourcc_teks(nilai: float) -> str:
    """Kode CAP_PROP_FOURCC OpenCV (float) -> empat huruf, mis. 1448695129.0 -> 'YUYV'."""
    n = int(nilai)
    return "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))


class KameraOpenCV:
    """Sumber frame BGR. Satu frame dipegang sekaligus; tidak ada yang ditulis ke disk.

    ``fourcc`` (mis. "YUYV" atau "MJPG") hanya berlaku untuk ``webcam:N``. Di Linux kamera
    dibuka lewat V4L2 dan format yang benar-benar dipakai driver dibaca kembali
    (``self.format_nyata``). Bila ``wajib_fourcc`` dan driver memakai format lain, kamera
    ditutup dan layanan berhenti dengan pesan jelas, karena V4L2 diam-diam jatuh ke format
    lain bila permintaan tidak didukung. Di Windows backend bawaan tidak bisa diverifikasi,
    sehingga format hanya diminta.
    """

    def __init__(self, spes: SpesKamera, lebar: int, tinggi: int, fps: int,
                 fourcc: str | None = None, wajib_fourcc: bool = False, cv2_mod=None,
                 platform: str | None = None):
        import sys

        if cv2_mod is None:
            import cv2 as cv2_mod
        cv2 = cv2_mod
        self.cv2 = cv2
        linux = (platform or sys.platform).startswith("linux")
        self.format_nyata: dict | None = None
        if spes.jenis == "csi":
            # Mode IMX219 1640x1232@30 tidak dipotong (ISU-195); frame diskalakan di nvvidconv.
            # shortcut: mode ini maksimal 30 FPS, ganti mode bila --fps di atas 30 dipakai.
            self.cap = cv2.VideoCapture(
                pipa_csi(spes.indeks, 1640, 1232, fps, keluaran=(lebar, tinggi)),
                cv2.CAP_GSTREAMER,
            )
        else:
            self.cap = (cv2.VideoCapture(spes.indeks, cv2.CAP_V4L2) if linux
                        else cv2.VideoCapture(spes.indeks))
            if fourcc:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, lebar)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, tinggi)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            saran = (
                "Periksa sensor-id dan bahwa OpenCV dibangun dengan GStreamer."
                if spes.jenis == "csi"
                else "Periksa indeks kamera dan bahwa kamera tidak dipakai aplikasi lain."
            )
            raise SystemExit(
                f"Kamera {spes.jenis}:{spes.indeks} tidak bisa dibuka. {saran}"
            )
        if spes.jenis == "webcam":
            self.format_nyata = {
                "fourcc": fourcc_teks(self.cap.get(cv2.CAP_PROP_FOURCC)),
                "lebar": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "tinggi": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": round(float(self.cap.get(cv2.CAP_PROP_FPS)), 2),
            }
            if fourcc and wajib_fourcc and linux:
                f = self.format_nyata
                if f["fourcc"] != fourcc or (f["lebar"], f["tinggi"]) != (lebar, tinggi):
                    self.cap.release()
                    raise SystemExit(
                        f"Kamera webcam:{spes.indeks} memakai {f['fourcc']} {f['lebar']}x{f['tinggi']}, "
                        f"bukan {fourcc} {lebar}x{tinggi}. Cek v4l2-ctl --list-formats-ext."
                    )

    def rgb(self) -> np.ndarray | None:
        ok, bgr = self.cap.read()
        if not ok:
            return None
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)

    def tutup(self) -> None:
        self.cap.release()


class TanganSimulasi:
    """Skenario berulang 6 detik: tunjuk melingkar, cubit, telapak ditahan, tangan hilang."""

    PERIODE = 6.0

    def __init__(self):
        self.t0 = time.monotonic()

    def titik(self, t: float) -> tuple[np.ndarray | None, float]:
        f = (t - self.t0) % self.PERIODE
        if f < 2.5:
            sudut = 2 * np.pi * f / 2.5
            pusat = (0.5 + 0.15 * np.cos(sudut), 0.55 + 0.1 * np.sin(sudut))
            return ts.tunjuk(pusat), 0.95
        if f < 3.0:
            return ts.cubit(0.15), 0.95
        if f < 3.3:
            return ts.tunjuk(), 0.95
        if f < 4.8:
            return ts.telapak(), 0.95
        return None, 0.0


class LayananGestur:
    def __init__(self, penerbit: Penerbit, setelan: SetelanGestur | None = None):
        self.p = penerbit
        self.mesin = MesinGestur(setelan)
        self.nomor = PenomorPeristiwa(penerbit.session_id)
        self.n_terbit = 0
        penerbit.langgan(topics.TOPIC_UI_COMMAND, topics.QOS_UI_COMMAND, self._perintah)

    def _perintah(self, payload: str) -> None:
        try:
            cmd = UiCommand.from_json(payload)
        except (ValueError, TypeError, KeyError) as e:
            log(NAMA, f"ui/command diabaikan, payload tidak sah: {e}")
            return
        self.mesin.set_fase_ukur(cmd.command in PERINTAH_FASE_UKUR)

    def langkah(self, lm, skor: float, t: float) -> int:
        n = 0
        for p in self.mesin.langkah(lm, skor, t):
            ev = self.nomor(p)
            self.p.terbit(
                topics.TOPIC_GESTURE_EVENT,
                ev.to_json(),
                ev.qos,
                topics.RETAIN_GESTURE_EVENT,
            )
            n += 1
        self.n_terbit += n
        return n


def setelan_dari_args(args) -> SetelanGestur:
    """ROI dari --area, lalu dari --berkas-area bila berkasnya ada, selain itu bawaan."""
    if getattr(args, "area", ""):
        try:
            x0, x1, y0, y1 = (float(v) for v in args.area.split(","))
        except ValueError as e:
            raise SystemExit(f"--area {args.area!r}: tulis x0,x1,y0,y1 dalam [0, 1] ({e})") from e
        return SetelanGestur(area_x=(x0, x1), area_y=(y0, y1))
    berkas = os.path.expanduser(getattr(args, "berkas_area", "") or "")
    if berkas and os.path.exists(berkas):
        ax, ay = muat_area(berkas)
        log(NAMA, f"ROI gestur dari {berkas}: x {ax}, y {ay}")
        return SetelanGestur(area_x=ax, area_y=ay)
    return SetelanGestur()


def kalibrasi(args) -> dict:
    """Rekam posisi tangan ``args.kalibrasi_area`` detik, tulis ROI ke ``args.berkas_area``."""
    from interaction.hand_tracker import PelacakTangan

    spes = urai_kamera(args.kamera)
    if spes.jenis == "sim":
        raise SystemExit("Kalibrasi butuh kamera nyata (--kamera csi:0 atau webcam:N).")
    berkas = os.path.expanduser(args.berkas_area or "")
    if not berkas:
        raise SystemExit(f"Isi --berkas-area atau {ENV_AREA} untuk menyimpan hasil kalibrasi.")
    cermin = SetelanGestur().cermin
    kamera = KameraOpenCV(spes, args.lebar, args.tinggi, args.fps, fourcc=args.fourcc or None)
    pelacak = PelacakTangan()
    titik, n_frame, mulai, detik_lalu = [], 0, time.monotonic(), -1
    log(NAMA, f"kalibrasi {args.kalibrasi_area} detik: gerakkan telunjuk ke empat sudut jangkauan")
    try:
        while time.monotonic() - mulai < args.kalibrasi_area:
            rgb = kamera.rgb()
            if rgb is None:
                time.sleep(0.05)
                continue
            lm, skor = pelacak.proses(rgb)
            del rgb
            n_frame += 1
            if lm is not None and skor >= SetelanGestur().skor_min:
                cx, cy = posisi_kursor(lm)
                titik.append((1.0 - cx if cermin else cx, cy))
            detik = int(time.monotonic() - mulai)
            if detik != detik_lalu:
                detik_lalu = detik
                log(NAMA, f"  detik {detik}: {len(titik)} titik tangan")
    finally:
        kamera.tutup()
        pelacak.tutup()
    ax, ay = kalibrasi_area(titik)
    info = {"n_titik": len(titik), "n_frame": n_frame, "detik": args.kalibrasi_area,
            "kamera": args.kamera, "dibuat": time.strftime("%Y-%m-%dT%H.%M.%S")}
    simpan_area(berkas, ax, ay, info)
    hasil = {"area_x": ax, "area_y": ay, **info, "berkas": berkas}
    log(NAMA, f"ROI tersimpan: {hasil}")
    return hasil


def jalankan(args) -> dict:
    spes = urai_kamera(args.kamera)
    p = buat_penerbit(args, NAMA)
    lay = LayananGestur(p, setelan_dari_args(args))
    kamera = pelacak = sim = pratinjau = None
    if spes.jenis == "sim":
        sim = TanganSimulasi()
    else:
        from interaction.hand_tracker import PelacakTangan
        from layanan.dokumentasi import Pratinjau, diizinkan

        kamera = KameraOpenCV(spes, args.lebar, args.tinggi, args.fps, fourcc=args.fourcc or None)
        if kamera.format_nyata:
            log(NAMA, f"format kamera {kamera.format_nyata}")
        pelacak = PelacakTangan()
        if diizinkan(getattr(args, "mode_dokumentasi", False)):
            pratinjau = Pratinjau(NAMA)
            log(NAMA, "MODE DOKUMENTASI menyala: pratinjau tampil, frame tidak disimpan")
    jeda = 1.0 / args.fps
    mulai = time.monotonic()
    n_frame = 0
    try:
        while args.detik <= 0 or time.monotonic() - mulai < args.detik:
            t = time.monotonic()
            if sim is not None:
                lm, skor = sim.titik(t)
            else:
                rgb = kamera.rgb()
                if rgb is None:
                    log(NAMA, "frame kosong dari kamera; mencoba lagi")
                    time.sleep(0.1)
                    continue
                lm, skor = pelacak.proses(rgb)
                if pratinjau is not None:
                    h, w = rgb.shape[:2]
                    px = None if lm is None else np.asarray(lm) * [w, h]
                    pratinjau.tampil(np.ascontiguousarray(rgb[:, :, ::-1]), px)
                del rgb
            lay.langkah(lm, skor, t)
            n_frame += 1
            if sim is not None:
                time.sleep(max(0.0, jeda - (time.monotonic() - t)))
    except KeyboardInterrupt:
        log(NAMA, "dihentikan")
    finally:
        if kamera is not None:
            kamera.tutup()
        if pelacak is not None:
            pelacak.tutup()
        if pratinjau is not None:
            pratinjau.tutup()
        p.tutup()
    durasi = time.monotonic() - mulai
    hasil = {
        "frame": n_frame,
        "fps": round(n_frame / durasi, 1) if durasi else 0.0,
        "peristiwa": lay.n_terbit,
    }
    log(NAMA, str(hasil))
    return hasil


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--kamera",
        default=os.environ.get(ENV_KAMERA, "sim"),
        help=f"webcam:N, csi:N, atau sim (bawaan sim, atau {ENV_KAMERA})",
    )
    ap.add_argument(
        "--mode-dokumentasi",
        action="store_true",
        help="pratinjau berlandmark untuk tangkapan layar peneliti; butuh MOODIN_MODE_DOKUMENTASI=1",
    )
    ap.add_argument("--lebar", type=int, default=640)
    ap.add_argument("--tinggi", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument(
        "--fourcc",
        default="",
        help="format webcam gestur, mis. MJPG (bawaan: format bawaan driver; tidak untuk csi)",
    )
    ap.add_argument(
        "--detik", type=float, default=0.0, help="berhenti setelah N detik (0 = terus)"
    )
    ap.add_argument("--area", default="", help="ROI kamera x0,x1,y0,y1 dalam [0, 1]")
    ap.add_argument(
        "--berkas-area",
        default=os.environ.get(ENV_AREA, ""),
        help=f"JSON ROI hasil kalibrasi (bawaan {ENV_AREA})",
    )
    ap.add_argument(
        "--kalibrasi-area",
        type=float,
        default=0.0,
        metavar="DETIK",
        help="mode kalibrasi ROI: rekam posisi tangan N detik, tulis ke --berkas-area, lalu keluar",
    )
    tambah_argumen_broker(ap)
    args = ap.parse_args()
    if args.kalibrasi_area > 0:
        kalibrasi(args)
    else:
        jalankan(args)


if __name__ == "__main__":
    main()
