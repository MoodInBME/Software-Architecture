"""V7 DISFA, tahap a dan b: skema landmark DISFA dan ekstraksi ulang 68 titik.

Tahap a (``--indeks``): pada satu frame subjek pertama, 66 titik bawaan DISFA (AAM) dicocokkan
dengan 68 titik iBUG dari YuNet + dlib memakai penugasan jarak minimum (Hungarian). Keluaran:
titik iBUG yang tidak punya pasangan di DISFA, peta indeks DISFA ke iBUG, dan dua PNG berlabel
indeks (hanya di folder keluaran lokal, tidak pernah ke repo atau cloud).

Tahap b (bawaan): setiap frame video kamera kiri diperkecil dari 1024 x 768 ke 640 x 480
(skala 0,625, rasio sama) agar ukuran wajah dalam piksel setara kamera cermin, lalu YuNet dan
dlib 68 titik dijalankan pada setiap frame, sama dengan ``layanan.inferensi``. Frame tanpa
wajah dicatat sebagai gagal dan dibiarkan NaN, tidak diisi. Mutu ekstraksi dibandingkan dengan
66 titik DISFA (diskalakan 0,625) pada titik yang berpasangan, dengan NME berdasar jarak sudut
mata luar.

    python -m scripts.validasi.v7_disfa_landmark --indeks
    python -m scripts.validasi.v7_disfa_landmark --proses 4

Masukan: ``<disfa>/Videos_LeftCamera/LeftVideoSN###_comp.avi``,
``<disfa>/Landmark_Points/SN###/frame_lm/SN###_####_lm.mat`` (66 x 2, frame mulai 0),
model YuNet dan dlib di ``<models>``. Keluaran di ``<runs>/disfa``: ``landmark68/SN###.npz``
(``lm`` F x 68 x 2 piksel 640 x 480, NaN bila gagal; ``gagal`` per frame; ``nme`` per frame),
``landmark68/SN###_gagal.csv``, ``v7_ekstraksi.json``, ``v7_indeks.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from scripts.validasi._umum import (
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    periksa_isi,
    tulis_json,
)

SKALA = 0.625  # 1024 x 768 ke 640 x 480
UKURAN_SISTEM = (640, 480)
MATA_LUAR = (36, 45)
# Dugaan awal (B18 bagian 4.2): 66 titik = iBUG-68 tanpa dua sudut bibir dalam (0-based).
HIPOTESIS_HILANG = (60, 64)


def berkas_lm_disfa(root: Path, sid: str, frame0: int) -> Path | None:
    """Berkas landmark DISFA untuk frame ``frame0`` (mulai 0), atau None.

    Penamaan di rilis DISFA tidak seragam antarsubjek: folder ``frame_lm`` atau ``tmp_frame_lm``,
    nama ``SN###_####_lm.mat`` (mulai 0) atau ``l#####_lm.mat`` (dianggap mulai 1, karena berkas
    pertamanya ``l00001``). Jumlah berkas beberapa subjek 4844 atau 4846, bukan 4845.
    """
    for sub in ("frame_lm", "tmp_frame_lm"):
        d = root / "Landmark_Points" / sid / sub
        for nama in (f"{sid}_{frame0:04d}_lm.mat", f"l{frame0 + 1:05d}_lm.mat"):
            if (d / nama).exists():
                return d / nama
    return None


def baca_lm_disfa(root: Path, sid: str, frame0: int) -> np.ndarray | None:
    from scipy.io import loadmat

    p = berkas_lm_disfa(root, sid, frame0)
    if p is None:
        return None
    pts = np.asarray(loadmat(str(p))["pts"], dtype=np.float64)
    return pts if pts.shape == (66, 2) and np.isfinite(pts).all() else None


def nme_subjek(tugas) -> dict:
    """Hitung ulang NME dari landmark68/SN###.npz yang sudah ada (tanpa membuka video)."""
    root, sid, folder, peta = tugas
    peta = np.asarray(peta)
    mata = [int(np.flatnonzero(peta == m)[0]) for m in MATA_LUAR]
    p = Path(folder) / f"{sid}.npz"
    lm = np.load(p)["lm"]
    nme = np.full(len(lm), np.nan)
    for i in range(len(lm)):
        g = baca_lm_disfa(Path(root), sid, i)
        if g is None or np.isnan(lm[i]).any():
            continue
        g = g * SKALA
        io = np.linalg.norm(g[mata[0]] - g[mata[1]])
        nme[i] = float(np.mean(np.linalg.norm(lm[i][peta] - g, axis=1)) / io)
    np.save(Path(folder) / f"{sid}_nme.npy", nme)  # berkas terpisah; npz landmark tidak ditulis ulang
    ada = np.isfinite(nme)
    return {
        "subjek": sid,
        "n_frame_dengan_acuan": int(ada.sum()),
        "nme_median": round(float(np.median(nme[ada])), 4) if ada.any() else None,
        "nme_rerata": round(float(np.mean(nme[ada])), 4) if ada.any() else None,
        "persen_nme_di_atas_0_08": round(100 * float(np.mean(nme[ada] > 0.08)), 2) if ada.any() else None,
    }


def tahap_nme(args, root: Path, keluaran: Path) -> dict:
    peta = json.loads((keluaran / "v7_indeks.json").read_text(encoding="utf-8"))["peta_semantik"]
    folder = keluaran / "landmark68"
    subjek = args.subjek or sorted(p.stem for p in folder.glob("SN*.npz"))
    with Pool(args.proses) as pool:
        per = list(pool.imap(nme_subjek, [(str(root), s, str(folder), peta) for s in subjek]))
    semua = np.concatenate([np.load(folder / f"{s}_nme.npy") for s in subjek])
    ada = np.isfinite(semua)
    lap = {
        "lingkungan": info_lingkungan(),
        "catatan": "NME terhadap 66 titik AAM DISFA (diskalakan 0,625), normalisasi jarak sudut mata luar acuan",
        "n_frame_dengan_acuan": int(ada.sum()),
        "nme_median": round(float(np.median(semua[ada])), 4),
        "nme_rerata": round(float(np.mean(semua[ada])), 4),
        "persen_nme_di_atas_0_08": round(100 * float(np.mean(semua[ada] > 0.08)), 2),
        "per_subjek": per,
    }
    tulis_json(keluaran / "v7_nme.json", lap)
    return lap


def video_kiri(root: Path, sid: str) -> Path:
    p = root / "Videos_LeftCamera" / f"LeftVideo{sid}_comp.avi"
    if not p.exists():
        raise SystemExit(f"Video {p} tidak ada")
    return p


def cocokkan_66_68(d66: np.ndarray, l68: np.ndarray) -> dict:
    """Penugasan 66 titik DISFA ke 68 titik iBUG dengan total jarak minimum."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    baris, kolom = linear_sum_assignment(cdist(d66, l68))
    peta = kolom[np.argsort(baris)]
    io = float(np.linalg.norm(l68[MATA_LUAR[0]] - l68[MATA_LUAR[1]]))
    jarak = np.linalg.norm(d66 - l68[peta], axis=1) / io
    hilang = sorted(set(range(68)) - set(peta.tolist()))
    urut = [i for i in range(68) if i not in HIPOTESIS_HILANG]
    j_urut = np.linalg.norm(d66 - l68[urut], axis=1) / io
    return {
        "peta_semantik": urut,
        "jarak_semantik_median": round(float(np.median(j_urut)), 4),
        "jarak_semantik_maks": round(float(j_urut.max()), 4),
        "jarak_semantik_bibir_dalam_disfa_60_65": [round(float(v), 4) for v in j_urut[60:]],
        "catatan": (
            "Penugasan jarak minimum tidak stabil di bibir dalam bila mulut tertutup; "
            "peta semantik (urutan titik dipertahankan, tanpa iBUG 60 dan 64) dipakai untuk NME"
        ),
        "ibug_tidak_ada_di_disfa": hilang,
        "peta_disfa_ke_ibug": peta.tolist(),
        "peta_urut_monoton": bool(np.all(np.diff(peta) > 0)),
        "sesuai_hipotesis_tanpa_60_64": peta.tolist() == urut,
        "jarak_dinormalisasi_median": round(float(np.median(jarak)), 4),
        "jarak_dinormalisasi_maks": round(float(jarak.max()), 4),
        "indeks_disfa_jarak_terbesar": int(np.argmax(jarak)),
    }


def gambar_indeks(bgr, titik: np.ndarray, warna, path: Path) -> None:
    import cv2

    x0, y0 = np.floor(titik.min(0) - 40).astype(int).clip(0)
    x1, y1 = np.ceil(titik.max(0) + 40).astype(int)
    potong = bgr[y0:y1, x0:x1].copy()
    k = 3
    potong = cv2.resize(potong, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    for i, (x, y) in enumerate((titik - [x0, y0]) * k):
        c = (int(round(x)), int(round(y)))
        cv2.circle(potong, c, 3, warna, -1)
        cv2.putText(
            potong,
            str(i),
            (c[0] + 4, c[1] - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            warna,
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), potong)


def tahap_indeks(args, root: Path, keluaran: Path) -> dict:
    import cv2

    from scripts.validasi.waktu_landmark import Jalur

    sid = args.subjek[0] if args.subjek else "SN001"
    cap = cv2.VideoCapture(str(video_kiri(root, sid)))
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Frame pertama {sid} tidak terbaca")
    d66 = baca_lm_disfa(root, sid, 0)
    if d66 is None:
        raise SystemExit(f"Landmark DISFA {sid} frame 0 tidak ada")
    jalur = Jalur(args.dlib_model, args.yunet_model)
    jalur.yunet.setInputSize((bgr.shape[1], bgr.shape[0]))
    kotak = jalur.kotak_yunet(bgr)
    if kotak is None:
        raise SystemExit("YuNet tidak menemukan wajah di frame 0")
    l68 = jalur.bentuk(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), kotak)
    hasil = {
        "subjek": sid,
        "frame": 0,
        "resolusi": [bgr.shape[1], bgr.shape[0]],
        **cocokkan_66_68(d66, l68),
    }
    gambar_indeks(bgr, d66, (0, 200, 0), keluaran / f"indeks66_disfa_{sid}_f0000.png")
    gambar_indeks(bgr, l68, (0, 0, 230), keluaran / f"indeks68_ibug_{sid}_f0000.png")
    tulis_json(keluaran / "v7_indeks.json", hasil)
    return hasil


def ekstrak_subjek(tugas) -> dict:
    root, sid, folder, dlib_model, yunet_model, peta = tugas
    import cv2

    from scripts.validasi.waktu_landmark import Jalur

    jalur = Jalur(dlib_model, yunet_model)
    jalur.yunet.setInputSize(UKURAN_SISTEM)
    peta = np.asarray(peta)
    # Indeks DISFA yang berpasangan dengan sudut mata luar iBUG (36, 45), untuk normalisasi NME.
    mata = [int(np.flatnonzero(peta == m)[0]) for m in MATA_LUAR]
    cap = cv2.VideoCapture(str(video_kiri(Path(root), sid)))
    lm, gagal, nme = [], [], []
    mulai = time.perf_counter()
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        kecil = cv2.resize(bgr, UKURAN_SISTEM, interpolation=cv2.INTER_AREA)
        kotak = jalur.kotak_yunet(kecil)
        if kotak is None:
            lm.append(np.full((68, 2), np.nan, np.float32))
            gagal.append(True)
            nme.append(np.nan)
            continue
        titik = jalur.bentuk(cv2.cvtColor(kecil, cv2.COLOR_BGR2RGB), kotak)
        lm.append(titik.astype(np.float32))
        gagal.append(False)
        d66 = baca_lm_disfa(Path(root), sid, len(lm) - 1)
        if d66 is None:
            nme.append(np.nan)
        else:
            d = d66 * SKALA
            io = np.linalg.norm(d[mata[0]] - d[mata[1]])
            nme.append(float(np.mean(np.linalg.norm(titik[peta] - d, axis=1)) / io))
    cap.release()
    lm, gagal, nme = np.stack(lm), np.array(gagal), np.array(nme)
    folder = Path(folder)
    np.savez_compressed(folder / f"{sid}.npz", lm=lm, gagal=gagal, nme=nme)
    with open(folder / f"{sid}_gagal.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame0", "alasan"])
        w.writerows([i, "tanpa_wajah"] for i in np.flatnonzero(gagal))
    ada = np.isfinite(nme)
    return {
        "subjek": sid,
        "n_frame": int(len(lm)),
        "n_gagal": int(gagal.sum()),
        "persen_gagal": round(100 * float(gagal.mean()), 2),
        "nme_median": round(float(np.median(nme[ada])), 4) if ada.any() else None,
        "nme_rerata": round(float(np.mean(nme[ada])), 4) if ada.any() else None,
        "persen_nme_di_atas_0_08": round(100 * float(np.mean(nme[ada] > 0.08)), 2)
        if ada.any()
        else None,
        "detik": round(time.perf_counter() - mulai, 1),
    }


def tahap_ekstraksi(args, root: Path, keluaran: Path) -> dict:
    indeks = keluaran / "v7_indeks.json"
    if not indeks.exists():
        raise SystemExit("Jalankan --indeks dulu: peta 66 ke 68 dipakai untuk NME")
    peta = np.array(
        json.loads(indeks.read_text(encoding="utf-8"))["peta_semantik"]
    )
    folder = keluaran / "landmark68"
    folder.mkdir(exist_ok=True)
    subjek = args.subjek or sorted(
        p.name for p in (root / "ActionUnit_Labels").glob("SN*")
    )
    tugas = [
        (str(root), s, str(folder), args.dlib_model, args.yunet_model, peta)
        for s in subjek
    ]
    with Pool(args.proses) as pool:
        per = list(pool.imap(ekstrak_subjek, tugas))
    for r in per:
        print(r)
    n = sum(r["n_frame"] for r in per)
    g = sum(r["n_gagal"] for r in per)
    lap = {
        "lingkungan": info_lingkungan(),
        "skala": SKALA,
        "ukuran_frame": list(UKURAN_SISTEM),
        "deteksi": "YuNet setiap frame, lalu dlib 68 titik (tanpa pelacakan, tanpa pengisian)",
        "n_frame": n,
        "n_gagal": g,
        "persen_gagal": round(100 * g / max(n, 1), 2),
        "per_subjek": per,
    }
    tulis_json(keluaran / "v7_ekstraksi.json", lap)
    return lap


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--disfa", default="D:/DISFA", help="folder DISFA (hanya dibaca)")
    ap.add_argument(
        "--dlib-model",
        default=bawaan("models", "shape_predictor_68_face_landmarks.dat"),
    )
    ap.add_argument(
        "--yunet-model", default=bawaan("models", "face_detection_yunet_2023mar.onnx")
    )
    ap.add_argument("--keluaran", default=bawaan("runs", "disfa"))
    ap.add_argument("--subjek", nargs="*", help="mis. SN001 SN002; bawaan semua")
    ap.add_argument("--proses", type=int, default=4)
    ap.add_argument("--indeks", action="store_true", help="tahap a saja")
    ap.add_argument("--nme-saja", action="store_true", help="hitung ulang NME dari landmark68 yang sudah ada")
    args = ap.parse_args()
    periksa_isi(args, "dlib_model", "yunet_model", "keluaran")
    keluaran = pastikan_di_luar_repo(args.keluaran)
    root = Path(args.disfa)
    if args.indeks:
        hasil = tahap_indeks(args, root, keluaran)
    elif args.nme_saja:
        hasil = tahap_nme(args, root, keluaran)
    else:
        hasil = tahap_ekstraksi(args, root, keluaran)
    print(
        json.dumps(
            {k: v for k, v in hasil.items() if k != "per_subjek"},
            ensure_ascii=False,
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
