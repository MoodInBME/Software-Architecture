"""Potongan wajah UBFC-rPPG untuk training STC-rPPG, lewat jalur detektor yang sama dengan Jetson.

Berbeda dengan ``data/loaders/prepare_data_ubfc.py`` era GEMASTIK (Haar cascade tiap frame,
margin 15 persen, float32), potongan di sini dibuat persis seperti ``scripts/bench_jetson.py``
dan layanan Jetson:

1. YuNet 2026may lewat ONNX Runtime (``data/preprocessing/yunet_ort.py``) tiap ``--tiap``
   frame, dilacak di antaranya; 68 landmark dlib di setiap frame;
2. potongan = kotak pembatas 68 landmark (tanpa margin), dijepit ke batas frame, diubah ke
   128 x 128 (``potong_wajah``);
3. frame tanpa wajah memakai potongan valid terakhir (sama dengan prepare lama) dan dicatat
   di ``valid``, agar proporsinya bisa dilaporkan.

PPG acuan diletakkan pada kisi waktu frame video dengan ``AcuanUBFCrPPG.seragam(fps)``
(timestamp ganda digabung, celah diinterpolasi).

Keluaran satu ``<subjek>.pt`` per subjek di ``--keluaran``: ``video`` uint8 (C, T, 128, 128),
``ppg`` float32 (T,), ``valid`` bool (T,), ``hr_mean``, ``fps``, ``subject``. Berkas berisi
citra wajah dan tunduk pada EULA UBFC-rPPG: simpan hanya di disk lokal, jangan ke repo atau
cloud. Subjek 21 dan 27 tidak boleh ditampilkan di publikasi.

    python -m scripts.stc_rppg.siapkan_ubfc_rppg --akar D:/UBFC-rPPG/DATASET_2 \
        --keluaran D:/moodin_runs/prepared/ubfc-rppg-stc \
        --dlib-model D:/models/shape_predictor_68_face_landmarks.dat \
        --yunet-model D:/models/face_detection_yunet_2026may.onnx --pekerja 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SISI = 128


def proses_subjek(
    nama: str, vid: str, gt: str, dlib_model: str, yunet_model: str, tiap: int
):
    import cv2

    from data.loaders.ubfc_rppg import baca_ground_truth
    from scripts.bench_jetson import potong_wajah
    from scripts.validasi.waktu_landmark import Jalur, Pelacak

    jalur = Jalur(dlib_model, yunet_model)
    pelacak = Pelacak(
        lambda fr: jalur.kotak_yunet(fr[0]), lambda fr, k: jalur.bentuk(fr[1], k), tiap
    )
    cap = cv2.VideoCapture(vid)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame, valid = [], []
    terakhir = np.zeros((SISI, SISI, 3), np.uint8)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lm, _ = pelacak.langkah((bgr, rgb))
            wajah = potong_wajah(rgb, lm) if lm is not None else None
            if wajah is not None:
                terakhir = cv2.resize(wajah, (SISI, SISI), interpolation=cv2.INTER_AREA)
            frame.append(terakhir)
            valid.append(wajah is not None)
    finally:
        cap.release()
    if not frame or not any(valid):
        return nama, None
    acuan = baca_ground_truth(gt)
    ppg, _ = acuan.seragam(fps)
    T = min(len(frame), len(ppg))
    hr = acuan.hr_oksimeter
    return nama, {
        "video": np.ascontiguousarray(np.stack(frame[:T]).transpose(3, 0, 1, 2)),
        "ppg": ppg[:T].astype(np.float32),
        "valid": np.asarray(valid[:T], bool),
        "hr_mean": float(np.mean(hr)) if hr.size else float("nan"),
        "fps": fps,
        "subject": nama,
        "n_frame_video": len(frame),
        "n_ppg": int(len(ppg)),
    }


def _tugas(arg):
    return proses_subjek(*arg)


def main():
    import torch

    from data.loaders.ubfc_rppg import daftar_subjek

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--akar", required=True, help="folder DATASET_2 berisi subjectN/")
    ap.add_argument("--keluaran", required=True)
    ap.add_argument("--dlib-model", required=True)
    ap.add_argument("--yunet-model", required=True)
    ap.add_argument(
        "--tiap",
        type=int,
        default=10,
        help="deteksi ulang tiap N frame (sama dengan Jetson)",
    )
    ap.add_argument("--pekerja", type=int, default=4)
    ap.add_argument("--subjek", nargs="*", help="batasi ke subjek tertentu (uji)")
    a = ap.parse_args()
    keluar = Path(a.keluaran)
    keluar.mkdir(parents=True, exist_ok=True)
    tugas = [
        (n, str(v), str(g), a.dlib_model, a.yunet_model, a.tiap)
        for n, v, g in daftar_subjek(a.akar)
        if (not a.subjek or n in a.subjek) and not (keluar / f"{n}.pt").exists()
    ]
    ringkas, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=a.pekerja) as ex:
        for f in as_completed([ex.submit(_tugas, t) for t in tugas]):
            nama, s = f.result()
            if s is None:
                ringkas[nama] = {"status": "tanpa wajah"}
                continue
            v = s.pop("valid")
            s["video"] = torch.from_numpy(s["video"])
            s["ppg"] = torch.from_numpy(s["ppg"])
            s["valid"] = torch.from_numpy(v)
            torch.save(s, keluar / f"{nama}.pt")
            ringkas[nama] = {
                "status": "ok",
                "frame": int(v.size),
                "proporsi_wajah": round(float(v.mean()), 4),
                "selisih_frame_ppg": s["n_frame_video"] - s["n_ppg"],
            }
            print(nama, ringkas[nama], flush=True)
    (keluar / "ringkasan_siapkan.json").write_text(
        json.dumps({"detik": round(time.time() - t0, 1), "subjek": ringkas}, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
