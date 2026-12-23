"""Layanan inferensi uji pendahuluan: kamera -> YuNet + dlib -> ST-GCN ONNX -> mood; CHROM -> HR.

Dipakai untuk halaman uji pendahuluan di laptop (dan nanti Jetson). Berbeda dengan
``inference.py`` era GEMASTIK (MediaPipe 468 titik), jalur ini mengikuti hasil V1 dan V2:

  1. wajah dideteksi YuNet tiap ``--tiap`` frame dan dilacak di antaranya; 68 landmark dlib;
  2. landmark dinormalisasi per frame (pusat centroid, skala jarak sudut mata luar) seperti
     data training AFEW-VA, diletakkan pada grid 30 Hz dari timestamp frame, celah diisi
     frame valid terdekat (``fill_missing``, sama dengan data training), lalu dipotong window
     90 frame geser 15. Window dengan frame gagal lebih dari ``maks_gagal`` (10 persen,
     keputusan bimbingan 8 Des) dibuang;
  3. ST-GCN b3 (ONNX) memberi valensi dan arousal per jendela; reratanya dipetakan ke lima
     kategori Tabel 3.3 dengan ``mood_rules``;
  4. HR dari CHROM pada rerata RGB pipi, karena STC-rPPG belum dilatih.

Mode (``--mode`` atau ``MOODIN_INFERENSI``; bawaan ``sim``):
  * ``sim``    tanpa kamera dan tanpa model: hasil tetap bertanda ``simulated: true``;
  * ``nyata``  kamera dan model di atas; hasil bertanda ``simulated: false``.

Gerbang mutu (kontrak 2.2.0, ADR-18): bila proporsi frame dengan wajah terlacak di
bawah ``--min-wajah`` atau SNR pulsa di bawah ``--min-snr-db``, hasil dikirim dengan
``quality_passed: false``, mood Netral, margin 0, tanpa HR. UI wajib menampilkan "data belum
cukup, ulangi", bukan kategori. Ambang bawaan bersifat sementara dan belum divalidasi.

Tingkat stres tidak dihitung: MLP ordinal menunggu Gate A dan ADR-18. Tidak ada frame,
landmark, atau sinyal mentah yang disimpan atau dikirim; yang keluar hanya angka agregat.

``--mode-dokumentasi`` (ditambah ``MOODIN_MODE_DOKUMENTASI=1``) menampilkan pratinjau kamera
dengan 68 landmark untuk tangkapan layar peneliti sendiri; frame tidak pernah disimpan
(``layanan/dokumentasi.py``, adendum ADR-14). Mati secara default.

    python -m layanan.inferensi --mode sim --tanpa-broker --detik 130
    python -m layanan.inferensi --mode nyata --kamera webcam:0 --stgcn-onnx D:/moodin_runs/v6_kuantisasi/stgcn_b3_T90_lipatan0_fp32.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from communication import topics
from communication.contracts import InferenceResult, SignalQuality, UiCommand
from layanan._umum import (
    Penerbit,
    buat_penerbit,
    log,
    mode_dari_env,
    tambah_argumen_broker,
)
from layanan.log_sesi import LogSesi, jarak_antar_frame
from models.stc_rppg.constants import HR_BAND_HZ

NAMA = "moodin-sw-inferensi"
ENV_MODE = "MOODIN_INFERENSI"
MODE = ("sim", "nyata")


@dataclass
class SetelanInferensi:
    durasi_s: float = 120.0  # fase_ukur di models/stress/config.yaml (window HRV 120 s)
    jendela: int = 90
    geser: int = 15
    fs_seragam: float = 30.0
    # Window landmark dengan proporsi frame gagal di atas ini dibuang (keputusan 8 Des).
    maks_gagal: float = 0.10
    # Ambang gerbang mutu sementara; belum divalidasi terhadap data.
    min_wajah: float = 0.8
    min_snr_db: float = -3.0


def snr_pulsa_db(
    sinyal: np.ndarray, fs: float, f_hr: float, lebar_hz: float = 0.1
) -> float:
    """SNR spektral gaya de Haan dan Jeanne (2013) di pita denyut.

    Sinyal = daya dalam +-lebar_hz di sekitar f_hr dan +-2 x lebar_hz di sekitar 2 x f_hr;
    derau = sisa daya di pita 0,75-4 Hz. Karena f_hr diambil dari sinyal itu sendiri (tanpa
    acuan), nilainya bias ke atas dibanding SNR dengan HR acuan.
    """
    x = np.asarray(sinyal, dtype=np.float64)
    x = x - x.mean()
    n = max(8192, 1 << int(np.ceil(np.log2(max(2, x.size)))))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(x.size), n)) ** 2
    pita = (f >= HR_BAND_HZ[0]) & (f <= HR_BAND_HZ[1])
    isi = pita & (
        (np.abs(f - f_hr) <= lebar_hz) | (np.abs(f - 2 * f_hr) <= 2 * lebar_hz)
    )
    derau = pita & ~isi
    ps, pd = float(p[isi].sum()), float(p[derau].sum())
    if ps <= 0 or pd <= 0:
        return float("-inf") if ps <= 0 else float("inf")
    return 10.0 * np.log10(ps / pd)


def hr_dari_rgb(
    t: np.ndarray, rgb: np.ndarray, fs: float
) -> tuple[float | None, float | None]:
    """(HR bpm, SNR dB) dari rerata RGB pipi; None bila sinyal tidak cukup."""
    from data.preprocessing.chrom import chrom

    ok = np.isfinite(rgb).all(axis=1)
    if ok.sum() < int(10 * fs):
        return None, None
    tg = np.arange(t[ok][0], t[ok][-1], 1.0 / fs)
    seragam = np.stack([np.interp(tg, t[ok], rgb[ok, k]) for k in range(3)], axis=1)
    try:
        pulsa = chrom(seragam, fs)
    except ValueError:
        return None, None
    n = max(8192, 1 << int(np.ceil(np.log2(pulsa.size))))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    p = np.abs(np.fft.rfft((pulsa - pulsa.mean()) * np.hanning(pulsa.size), n)) ** 2
    pita = (f >= HR_BAND_HZ[0]) & (f <= HR_BAND_HZ[1])
    f_hr = float(f[pita][np.argmax(p[pita])])
    return 60.0 * f_hr, snr_pulsa_db(pulsa, fs, f_hr)


def jendela_landmark(
    lm: np.ndarray, T: int, geser: int, valid: np.ndarray | None = None, maks_gagal: float = 1.0
) -> np.ndarray:
    """(N, 2, T, 68) dari deret (F, 68, 2) yang sudah dinormalisasi dan diisi; N bisa 0.

    Bila ``valid`` (F,) diberikan, window dengan proporsi frame tidak valid di atas
    ``maks_gagal`` dibuang.
    """
    awal = list(range(0, lm.shape[0] - T + 1, geser))
    if valid is not None:
        awal = [s for s in awal if 1.0 - float(valid[s : s + T].mean()) <= maks_gagal]
    if not awal:
        return np.zeros((0, 2, T, 68), np.float32)
    return np.stack([lm[s : s + T].transpose(2, 0, 1) for s in awal]).astype(np.float32)


def ke_grid(t: np.ndarray, seq: np.ndarray, fs: float) -> np.ndarray:
    """Letakkan deret (F, 68, 2) bertimestamp ``t`` (detik) pada grid seragam ``fs`` Hz.

    Tiap titik grid mengambil frame terdekat dalam setengah periode grid; bila tidak ada
    (kamera tersendat, frame jatuh), titik itu NaN dan dihitung sebagai frame gagal. Frame
    tanpa landmark juga NaN. Dengan begitu jumlah frame per window selalu sesuai 3 detik,
    tidak bergantung pada laju kamera yang berubah-ubah.
    """
    t = np.asarray(t, np.float64)
    if t.size == 0:
        return np.zeros((0, 68, 2), np.float32)
    tg = t[0] + np.arange(int(np.floor((t[-1] - t[0]) * fs)) + 1) / fs
    i = np.clip(np.searchsorted(t, tg), 1, t.size - 1) if t.size > 1 else np.zeros(tg.size, int)
    if t.size > 1:
        kiri = np.abs(tg - t[i - 1]) <= np.abs(t[i] - tg)
        i = np.where(kiri, i - 1, i)
    dekat = np.abs(t[i] - tg) <= 0.5 / fs + 1e-9
    out = np.asarray(seq, np.float32)[i].copy()
    out[~dekat] = np.nan
    return out


def snr_berjalan(t: list[float], rgb: list[np.ndarray], fs: float, detik: float = 15.0) -> float | None:
    """SNR pulsa (dB) dari ``detik`` terakhir untuk badge kualitas selama pengukuran.

    Jendela dipilih dari cap waktu, bukan jumlah frame, karena laju kamera bisa turun. None
    bila data belum 10 detik atau SNR tidak finite (patch Jetson 13 Des, ISU-183).
    """
    if not t:
        return None
    ta = np.asarray(t, np.float64)
    pilih = ta >= ta[-1] - detik
    _, snr = hr_dari_rgb(ta[pilih], np.asarray(rgb, np.float64)[pilih], fs)
    return None if snr is None or not np.isfinite(snr) else round(float(snr), 2)


@dataclass
class SesiUkur:
    """Pengumpul satu fase ukur: hanya landmark dan rerata RGB di memori, dibuang setelah selesai."""

    session_id: str
    mulai: float | None = None  # waktu frame pertama sesi, dari jam pemanggil
    t: list[float] = field(default_factory=list)
    lm: list[np.ndarray | None] = field(default_factory=list)
    rgb: list[np.ndarray] = field(default_factory=list)

    def tambah(
        self, t: float, lm68: np.ndarray | None, rgb_pipi: np.ndarray | None
    ) -> None:
        self.t.append(t)
        self.lm.append(None if lm68 is None else np.asarray(lm68, np.float32))
        self.rgb.append(
            np.full(3, np.nan) if rgb_pipi is None else np.asarray(rgb_pipi, np.float64)
        )

    def selesai(
        self, prediksi_va, s: SetelanInferensi, simulasi: bool = False
    ) -> InferenceResult:
        from data.preprocessing.affect_windows import (
            fill_missing,
            normalize_landmarks_seq,
        )
        from models.st_gcn_graph_tran.labels import MOOD_CLASSES
        from models.st_gcn_graph_tran.mood_rules import (
            MOOD_TO_ID,
            decision_margin,
            va_to_mood_prediction,
        )

        n = len(self.t)
        rasio = sum(x is not None for x in self.lm) / n if n else 0.0
        hr, snr = (
            hr_dari_rgb(np.asarray(self.t), np.asarray(self.rgb), s.fs_seragam)
            if n
            else (None, None)
        )
        x = None
        if rasio > 0:
            seq = np.stack(
                [
                    np.full((68, 2), np.nan, np.float32) if v is None else v
                    for v in self.lm
                ]
            )
            seq = ke_grid(np.asarray(self.t), normalize_landmarks_seq(seq), s.fs_seragam)
            seq, valid = fill_missing(seq)
            x = jendela_landmark(seq, s.jendela, s.geser, valid, s.maks_gagal)
        lulus = (
            rasio >= s.min_wajah
            and snr is not None
            and snr >= s.min_snr_db
            and x is not None
            and len(x) > 0
        )
        umum = dict(
            session_id=self.session_id,
            simulated=simulasi,
            face_tracked_ratio=round(rasio, 3),
            pulse_snr_db=None
            if snr is None or not np.isfinite(snr)
            else round(float(snr), 2),
        )
        self.t, self.lm, self.rgb = [], [], []  # buang data mentah sesi
        if not lulus:
            return InferenceResult(
                mood_id=MOOD_TO_ID["Netral"],
                mood_label="Netral",
                decision_margin=0.0,
                valence=0.0,
                arousal=0.0,
                quality_passed=False,
                **umum,
            )
        va = np.asarray(prediksi_va(x), dtype=np.float64).clip(-1, 1).mean(axis=0)
        label = va_to_mood_prediction(float(va[0]), float(va[1]))
        return InferenceResult(
            mood_id=MOOD_TO_ID[label],
            mood_label=MOOD_CLASSES[MOOD_TO_ID[label]],
            decision_margin=decision_margin(
                float(va[0]), float(va[1]), face_conf=rasio
            ),
            valence=float(va[0]),
            arousal=float(va[1]),
            heart_rate_bpm=round(float(hr), 1),
            physio_used=True,
            quality_passed=True,
            **umum,
        )


class LayananInferensi:
    """Mesin keadaan fase ukur, terpisah dari kamera agar bisa diuji dengan frame tiruan."""

    def __init__(
        self,
        penerbit: Penerbit,
        prediksi_va,
        setelan: SetelanInferensi | None = None,
        simulasi: bool = False,
        log_sesi: LogSesi | None = None,
    ):
        self.p, self.prediksi_va, self.simulasi = penerbit, prediksi_va, simulasi
        self.log_sesi = log_sesi
        self.s = setelan or SetelanInferensi()
        self.sesi: SesiUkur | None = None
        self._kunci = threading.Lock()
        self._kualitas_terakhir = 0.0
        self.n_hasil = 0
        penerbit.langgan(topics.TOPIC_UI_COMMAND, topics.QOS_UI_COMMAND, self._perintah)

    def _perintah(self, payload: str) -> None:
        try:
            c = UiCommand.from_json(payload)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
            log(NAMA, f"perintah UI ditolak: {e}")
            return
        batal = None
        with self._kunci:
            if c.command == "start_session":
                batal, self.sesi = self.sesi, SesiUkur(session_id=c.session_id)
            elif c.command == "end_session":
                batal, self.sesi = self.sesi, None  # batal: data sesi dibuang tanpa hasil
        self._catat(c.session_id, "perintah", command=c.command)
        if batal is not None:
            self._catat(
                batal.session_id,
                "fase_ukur_batal",
                n_frame=len(batal.t),
                **jarak_antar_frame(batal.t),
            )

    def _catat(self, session_id: str, peristiwa: str, **data) -> None:
        if self.log_sesi is not None:
            self.log_sesi.catat(session_id, peristiwa, **data)

    @property
    def aktif(self) -> bool:
        return self.sesi is not None

    def langkah(
        self, t: float, lm68: np.ndarray | None, rgb_pipi: np.ndarray | None
    ) -> InferenceResult | None:
        with self._kunci:
            sesi = self.sesi
            if sesi is None:
                return None
            if sesi.mulai is None:
                sesi.mulai = t
                self._catat(sesi.session_id, "fase_ukur_mulai", t_frame_s=round(t, 6))
            sesi.tambah(t, lm68, rgb_pipi)
            if t - self._kualitas_terakhir >= 1.0:
                self._kualitas_terakhir = t
                sq = SignalQuality(
                    session_id=sesi.session_id,
                    face_detected=lm68 is not None,
                    snr_db=snr_berjalan(sesi.t, sesi.rgb, self.s.fs_seragam),
                )
                self.p.terbit(
                    topics.TOPIC_SIGNAL_QUALITY, sq.to_json(), topics.QOS_SIGNAL_QUALITY
                )
            if t - sesi.mulai < self.s.durasi_s:
                return None
            self.sesi = None
        n_frame, jarak = len(sesi.t), jarak_antar_frame(sesi.t)
        hasil = sesi.selesai(self.prediksi_va, self.s, self.simulasi)
        self.p.terbit(
            topics.TOPIC_INFERENCE_RESULT, hasil.to_json(), topics.QOS_INFERENCE_RESULT
        )
        self.n_hasil += 1
        self._catat(
            sesi.session_id,
            "fase_ukur_selesai",
            t_frame_s=round(t, 6),
            durasi_s=round(t - sesi.mulai, 3),
            n_frame=n_frame,
            hr_bpm=hasil.heart_rate_bpm,
            quality_passed=hasil.quality_passed,
            simulated=hasil.simulated,
            **jarak,
        )
        return hasil


POTONG_ONNX = 8
PENYEDIA_ONNX = ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")


def prediktor_onnx(path: str, potong: int = POTONG_ONNX):
    """Fungsi (N, 2, T, 68) -> (N, 2) dari ST-GCN ONNX (batch dinamis dari v6_kuantisasi).

    Satu sesi 120 detik menghasilkan sekitar 235 window. Menjalankan semuanya dalam satu batch
    membuat arena memori CPU ONNX Runtime tumbuh ratusan MB dan tidak dilepas, sehingga di
    Jetson 8 GB proses bisa dihentikan OOM killer ("Killed"). Karena itu jendela dijalankan per
    ``potong`` dan arena CPU dimatikan. Penyedia dipilih eksplisit (TensorRT, CUDA, CPU) agar
    penyedia lain di daftar ONNX Runtime (misalnya Azure) tidak ikut terpilih.
    """
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.enable_cpu_mem_arena = False
    tersedia = ort.get_available_providers()
    sesi = ort.InferenceSession(path, o, providers=[p for p in PENYEDIA_ONNX if p in tersedia])

    def prediksi(x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, np.float32)
        if len(x) == 0:
            return np.zeros((0, 2), np.float32)
        return np.concatenate(
            [sesi.run(None, {"masukan": x[i : i + potong]})[0] for i in range(0, len(x), potong)]
        )

    return prediksi


class SumberWajahSimulasi:
    """Wajah sintetis untuk mode sim: landmark diam dengan derau kecil dan RGB berdenyut 72 bpm."""

    def __init__(self, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        sudut = np.linspace(0, 2 * np.pi, 68, endpoint=False)
        self.dasar = np.stack(
            [320 + 80 * np.cos(sudut), 240 + 100 * np.sin(sudut)], axis=1
        )
        self.dasar[36], self.dasar[45] = (280, 210), (360, 210)

    def frame(self, t: float):
        lm = self.dasar + self.rng.normal(0, 0.5, self.dasar.shape)
        denyut = np.sin(2 * np.pi * 1.2 * t)
        rgb = np.array([150 + 0.6 * denyut, 110 + 1.0 * denyut, 90 + 0.4 * denyut])
        return lm, rgb + self.rng.normal(0, 0.05, 3)


def jalankan(args) -> dict:
    from data.preprocessing.roi68 import rerata_rgb_roi68

    mode = mode_dari_env(ENV_MODE, MODE, "sim", args.mode)
    pratinjau = None
    p = buat_penerbit(args, NAMA)
    s = SetelanInferensi(
        durasi_s=args.durasi,
        min_wajah=args.min_wajah,
        min_snr_db=args.min_snr_db,
        maks_gagal=args.maks_gagal,
    )
    log_sesi = LogSesi(args.log_sesi)
    log(NAMA, f"log waktu sesi di {log_sesi.folder}")
    if mode == "sim":
        prediksi = lambda x: np.tile([[0.4, -0.3]], (len(x), 1))  # noqa: E731
        lay = LayananInferensi(p, prediksi, s, simulasi=True, log_sesi=log_sesi)
        sumber, kamera, pelacak = SumberWajahSimulasi(), None, None
    else:
        from layanan.gestur import FOURCC_WAJAH, KameraOpenCV, urai_kamera
        from scripts.validasi.waktu_landmark import Jalur, Pelacak

        if not (args.stgcn_onnx and args.dlib_model and args.yunet_model):
            raise SystemExit(
                "Mode nyata butuh --stgcn-onnx, --dlib-model, dan --yunet-model."
            )
        lay = LayananInferensi(p, prediktor_onnx(args.stgcn_onnx), s, log_sesi=log_sesi)
        kamera = KameraOpenCV(urai_kamera(args.kamera), 640, 480, 30,
                              fourcc=FOURCC_WAJAH, wajib_fourcc=True)
        if kamera.format_nyata:
            log(NAMA, f"format kamera wajah {kamera.format_nyata}")
        jalur = Jalur(args.dlib_model, args.yunet_model)
        from layanan.dokumentasi import Pratinjau, diizinkan

        if diizinkan(args.mode_dokumentasi):
            pratinjau = Pratinjau(NAMA)
            log(NAMA, "MODE DOKUMENTASI menyala: pratinjau tampil, frame tidak disimpan")
        pelacak = Pelacak(
            lambda fr: jalur.kotak_yunet(fr[0]),
            lambda fr, k: jalur.bentuk(fr[1], k),
            args.tiap,
        )
        sumber = None
    log(NAMA, f"mode {mode}; tunggu start_session dari UI")
    mulai, n = time.monotonic(), 0
    try:
        while args.detik <= 0 or time.monotonic() - mulai < args.detik:
            t = time.monotonic()
            if sumber is not None:
                if mode == "sim" and args.tanpa_broker and not lay.aktif and n == 0:
                    # Tanpa broker tidak ada UI: mulai satu sesi sendiri agar alurnya terlihat.
                    lay._perintah(
                        UiCommand(
                            session_id=p.session_id, command="start_session"
                        ).to_json()
                    )
                lm, rgb = sumber.frame(t) if lay.aktif else (None, None)
                time.sleep(1 / 30)
            else:
                rgb_frame = kamera.rgb()
                if rgb_frame is None:
                    time.sleep(0.05)
                    continue
                bgr = rgb_frame[:, :, ::-1].copy()
                lm = None
                if lay.aktif:
                    lm, _ = pelacak.langkah((bgr, rgb_frame))
                rgb = rerata_rgb_roi68(bgr, lm) if lm is not None else None
                if pratinjau is not None:
                    pratinjau.tampil(bgr, lm)
                del bgr, rgb_frame  # tidak ada frame yang disimpan (ADR-14)
            if lay.langkah(t, lm, rgb) is not None:
                log(NAMA, "hasil sesi terkirim")
            n += 1
    except KeyboardInterrupt:
        log(NAMA, "dihentikan")
    finally:
        if kamera is not None:
            kamera.tutup()
        if pratinjau is not None:
            pratinjau.tutup()
        p.tutup()
    return {"frame": n, "hasil": lay.n_hasil}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=MODE, help=f"bawaan dari {ENV_MODE}, atau sim")
    ap.add_argument(
        "--kamera", default="webcam:0", help="webcam:N atau csi:N (mode nyata)"
    )
    ap.add_argument("--stgcn-onnx", default=os.environ.get("MOODIN_STGCN_ONNX"))
    ap.add_argument("--dlib-model", default=os.environ.get("MOODIN_DLIB_MODEL"))
    ap.add_argument("--yunet-model", default=os.environ.get("MOODIN_YUNET_MODEL"))
    ap.add_argument(
        "--tiap", type=int, default=10, help="deteksi ulang wajah tiap N frame"
    )
    ap.add_argument("--durasi", type=float, default=120.0, help="lama fase ukur (s)")
    ap.add_argument(
        "--maks-gagal", type=float, default=0.10,
        help="buang window landmark dengan proporsi frame gagal di atas ini",
    )
    ap.add_argument(
        "--mode-dokumentasi",
        action="store_true",
        help="pratinjau 68 landmark untuk tangkapan layar peneliti; butuh MOODIN_MODE_DOKUMENTASI=1",
    )
    ap.add_argument(
        "--log-sesi",
        help="folder log waktu sesi (bawaan MOODIN_LOG_SESI atau ~/moodin_runs/log_sesi)",
    )
    ap.add_argument("--min-wajah", type=float, default=0.8)
    ap.add_argument("--min-snr-db", type=float, default=-3.0)
    ap.add_argument(
        "--detik", type=float, default=0.0, help="berhenti setelah N detik (0 = terus)"
    )
    tambah_argumen_broker(ap)
    log(NAMA, str(jalankan(ap.parse_args())))


if __name__ == "__main__":
    main()
