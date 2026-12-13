"""Detektor wajah YuNet lewat ONNX Runtime, satu jalur untuk laptop dan Jetson.

Masalah (sesi 19): laptop mengekstrak landmark DISFA dan V1 dengan ``cv2.FaceDetectorYN``
OpenCV 4.10 dan ``face_detection_yunet_2023mar.onnx``. Jetson memakai OpenCV sistem 4.6
yang tidak bisa memuat 2023mar, lalu dipasang berkas 2022mar dari repositori Hugging Face
pihak ketiga yang melaporkan wajah pada gambar hitam. Berkas 2022mar resmi pun gagal dimuat
OpenCV 4.10 (``Layer with requested id=-1 not found``). Jadi satu berkas model tidak bisa
dipakai lewat ``FaceDetectorYN`` di kedua perangkat.

Solusi: ``face_detection_yunet_2026may.onnx`` resmi opencv_zoo (bobot 2023mar yang diekspor
ulang dengan tinggi dan lebar dinamis) dijalankan dengan ONNX Runtime dan dekode NumPy di
modul ini. Uji di laptop (441 gambar: 300 gambar 300-W, 120 frame DISFA, gambar hitam dan
noise, kanvas 640 x 480): jumlah wajah sama di semua gambar, selisih kotak maksimum
0,00015 px dan skor 1,3e-6 terhadap ``FaceDetectorYN`` OpenCV 4.10 dengan 2023mar. Landmark
DISFA dan V1 yang sudah diekstrak tetap sah tanpa ekstraksi ulang. Dengan berkas 2023mar
(masukan tetap 640 x 640) lewat ORT, frame harus diberi padding sampai 640 baris dan
hasilnya bergeser (p95 2,9 px), jadi 2023mar lewat ORT tidak dipakai.

Dekode mengikuti ``modules/objdetect/src/face_detect.cpp`` OpenCV 4.8 ke atas:

* masukan BGR uint8 sebagai float32 tanpa skala dan tanpa mean, NCHW, padding nol di kanan
  dan bawah sampai kelipatan 32;
* tiap stride 8, 16, 32: skor = sqrt(clip(cls) x clip(obj)); pusat kotak = (kolom + dx,
  baris + dy) x stride; lebar dan tinggi = exp(dw, dh) x stride; lima titik kunci
  (kolom + kx, baris + ky) x stride;
* NMS dengan ``cv2.dnn.NMSBoxes`` (sama di OpenCV 4.6 dan 4.10).

Keluaran ``detect`` sama dengan ``cv2.FaceDetectorYN.detect``: ``(1, wajah)`` dengan
``wajah`` (N, 15) float32 [x, y, w, h, 10 koordinat titik kunci, skor] atau ``None``.
Tidak ada frame yang disimpan.
"""

from __future__ import annotations

import numpy as np

STRIDE = (8, 16, 32)
SISI_MODEL = 640


class DetektorYuNetORT:
    def __init__(
        self,
        path: str,
        ukuran: tuple[int, int] = (640, 480),
        skor_min: float = 0.6,
        nms: float = 0.3,
        top_k: int = 5000,
        penyedia: tuple[str, ...] = ("CPUExecutionProvider",),
        sesi=None,
    ):
        if sesi is None:
            import onnxruntime as ort

            o = ort.SessionOptions()
            o.enable_cpu_mem_arena = False
            tersedia = ort.get_available_providers()
            sesi = ort.InferenceSession(
                path, o, providers=[p for p in penyedia if p in tersedia] or tersedia
            )
        self.sesi = sesi
        inp = self.sesi.get_inputs()[0]
        self.nama_masukan = inp.name
        bentuk = inp.shape
        self.H = bentuk[2] if isinstance(bentuk[2], int) else None
        self.W = bentuk[3] if isinstance(bentuk[3], int) else None
        self.nama_keluaran = [o.name for o in self.sesi.get_outputs()]
        wajib = {f"{k}_{s}" for k in ("cls", "obj", "bbox", "kps") for s in STRIDE}
        if not wajib <= set(self.nama_keluaran):
            raise ValueError(
                "Model bukan YuNet 2023mar (keluaran cls/obj/bbox/kps per stride tidak ada). "
                "Berkas 2022mar tidak didukung; lihat docs/sumber-model.md."
            )
        self.skor_min, self.nms, self.top_k = skor_min, nms, top_k
        self.setInputSize(ukuran)

    # Nama metode mengikuti cv2.FaceDetectorYN agar bisa saling ganti.
    def setInputSize(self, ukuran: tuple[int, int]) -> None:  # noqa: N802
        w, h = int(ukuran[0]), int(ukuran[1])
        pw, ph = ((w - 1) // 32 + 1) * 32, ((h - 1) // 32 + 1) * 32
        if self.W is not None and (pw > self.W or ph > self.H):
            raise ValueError(
                f"Frame {w}x{h} lebih besar dari masukan model {self.W}x{self.H}"
            )
        self.w, self.h = w, h
        self.pw, self.ph = self.W or pw, self.H or ph

    def _masukan(self, bgr: np.ndarray) -> np.ndarray:
        if bgr.shape[:2] != (self.h, self.w):
            raise ValueError(
                f"Frame {bgr.shape[1]}x{bgr.shape[0]} berbeda dengan setInputSize {self.w}x{self.h}"
            )
        x = np.zeros((1, 3, self.ph, self.pw), np.float32)
        x[0, :, : self.h, : self.w] = np.transpose(bgr, (2, 0, 1))
        return x

    def detect(self, bgr: np.ndarray):
        import cv2

        keluar = dict(
            zip(
                self.nama_keluaran,
                self.sesi.run(None, {self.nama_masukan: self._masukan(bgr)}),
            )
        )
        kotak, skor, kps = [], [], []
        for s in STRIDE:
            kol, bar = self.pw // s, self.ph // s
            cls = np.clip(keluar[f"cls_{s}"].reshape(-1), 0.0, 1.0)
            obj = np.clip(keluar[f"obj_{s}"].reshape(-1), 0.0, 1.0)
            sk = np.sqrt(cls * obj)
            pilih = np.nonzero(sk >= self.skor_min)[0]
            if pilih.size == 0:
                continue
            bb = keluar[f"bbox_{s}"].reshape(-1, 4)[pilih]
            kp = keluar[f"kps_{s}"].reshape(-1, 10)[pilih]
            c = (pilih % kol).astype(np.float32)
            r = (pilih // kol).astype(np.float32)
            if r.max(initial=0) >= bar:
                raise ValueError("Ukuran keluaran model tidak cocok dengan grid stride")
            cx, cy = (c + bb[:, 0]) * s, (r + bb[:, 1]) * s
            w, h = np.exp(bb[:, 2]) * s, np.exp(bb[:, 3]) * s
            kotak.append(np.stack([cx - w / 2, cy - h / 2, w, h], axis=1))
            titik = kp.reshape(-1, 5, 2).copy()
            titik[:, :, 0] = (titik[:, :, 0] + c[:, None]) * s
            titik[:, :, 1] = (titik[:, :, 1] + r[:, None]) * s
            kps.append(titik.reshape(-1, 10))
            skor.append(sk[pilih])
        if not kotak:
            return 1, None
        kotak, skor, kps = (
            np.concatenate(kotak),
            np.concatenate(skor),
            np.concatenate(kps),
        )
        idx = cv2.dnn.NMSBoxes(
            kotak.tolist(), skor.tolist(), self.skor_min, self.nms, top_k=self.top_k
        )
        idx = np.asarray(idx, int).reshape(-1)
        if idx.size == 0:
            return 1, None
        wajah = np.hstack([kotak[idx], kps[idx], skor[idx, None]]).astype(np.float32)
        return 1, wajah


def masukan_dinamis(path: str) -> bool:
    """True bila tinggi dan lebar masukan model berupa dimensi simbolik (mis. 2026may)."""
    import onnx

    dim = onnx.load(path, load_external_data=False).graph.input[0].type.tensor_type.shape.dim
    return not (dim[2].dim_value and dim[3].dim_value)


def buat_detektor(
    path: str,
    ukuran: tuple[int, int] = (640, 480),
    skor_min: float = 0.6,
    nms: float = 0.3,
    top_k: int = 5000,
    mesin: str = "auto",
):
    """Detektor YuNet.

    ``auto``: ORT untuk model bermasukan dinamis (2026may, jalur bawaan laptop dan Jetson),
    ``cv2.FaceDetectorYN`` untuk model bermasukan tetap (2023mar, untuk mengulang hasil lama).
    ``ort`` dan ``cv2`` memaksa salah satu.
    """
    if mesin not in ("auto", "ort", "cv2"):
        raise ValueError("mesin harus 'auto', 'ort', atau 'cv2'")
    if mesin == "auto":
        mesin = "ort" if masukan_dinamis(path) else "cv2"
    if mesin == "ort":
        return DetektorYuNetORT(path, ukuran, skor_min, nms, top_k)
    import cv2

    return cv2.FaceDetectorYN.create(path, "", ukuran, skor_min, nms, top_k)
