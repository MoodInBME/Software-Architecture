"""Kalibrasi kotak YuNet ke gaya kotak detektor HOG dlib, dari data yang terpisah dari uji V1.

shape_predictor_68 dlib dilatih dengan kotak dari detektor HOG dlib. Kotak YuNet lebih
tinggi dan bergeser ke atas, sehingga prediktor menerima wajah di posisi yang tidak
pernah ia lihat saat dilatih. Skrip ini mencari empat parameter yang memetakan kotak
YuNet ke kotak HOG pada gambar yang sama:

    cx_dlib = cx_yunet + dx * w_yunet      w_dlib = sw * w_yunet
    cy_dlib = cy_yunet + dy * h_yunet      h_dlib = sh * h_yunet

Tiap parameter adalah median atas pasangan kotak. Hanya pasangan yang kedua kotaknya
beririsan dengan kotak anotasi (IoU >= 0,3) yang dipakai.

Sumber data pemasangan (``--sumber``):
  * ``300w``: bagian latih 300-W (lfpw/trainset, helen/trainset, afw). Folder 01_Indoor,
    02_Outdoor, testset, dan ibug dilewati.
  * ``afewva``: frame AFEW-VA dengan anotasi 68 titik per frame. Satu frame (tengah klip)
    per klip, klip diambil bergiliran antaraktor, paling banyak ``--maks`` frame.

Penjaga kebocoran: sha1 isi semua citra uji V1 (``--root-uji``, 01_Indoor dan 02_Outdoor)
dihitung dulu. Skrip berhenti bila ada citra latih dengan hash sama, atau dengan nama berkas sama
walau isinya berbeda. Penjaga nama folder saja tidak cukup: salinan 01_Indoor dan 02_Outdoor di
folder 300w_latih (25 Nov) lolos, dan 7 dari 600 salinannya bahkan berbeda isi dari aslinya.
Salinan yang dikodekan ulang dengan nama baru tetap tidak tertangkap.

Lokasi bawaan dibaca dari config/paths.local.yaml (kunci w300, afew_va, models, runs).

    python -m scripts.validasi.v1_kalibrasi_yunet --sumber afewva --maks 1000
    python -m scripts.validasi.v1_kalibrasi_yunet --tandai-tidak-sah D:/moodin_runs/v1_kalibrasi/kalibrasi_yunet_dlib.json

Hasil ``kalibrasi_yunet_dlib.json`` lalu dipakai V1 lewat ``--kalibrasi``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.validasi._umum import (
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    tulis_json,
)
from scripts.validasi.v1_nme_300w import IOU_MIN, baca_pts, daftar_gambar, iou, kotak

# ibug adalah subset uji "challenging" pada protokol 300-W yang umum, jadi ikut dilewati.
FOLDER_UJI = {"01_indoor", "02_outdoor", "testset", "ibug"}
KUNCI = ("dx", "dy", "sw", "sh")
EKSTENSI_CITRA = (".png", ".jpg", ".jpeg")
STATUS_TIDAK_SAH = "tidak sah, data latih tumpang tindih dengan data uji"


def daftar_latih(root) -> list[tuple[Path, Path]]:
    """Pasangan (gambar, .pts) di bawah root, tanpa folder uji."""
    root = Path(root)
    out = []
    for pts in sorted(root.rglob("*.pts")):
        bagian = {p.lower() for p in pts.relative_to(root).parts[:-1]}
        if bagian & FOLDER_UJI:
            continue
        for ext in EKSTENSI_CITRA:
            img = pts.with_suffix(ext)
            if img.exists():
                out.append((img, pts))
                break
    return out


def sha1_berkas(path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def hash_uji(root_uji) -> dict[str, Path]:
    """sha1 -> path untuk semua citra uji V1 di root_uji."""
    pasangan = daftar_gambar(root_uji)
    if not pasangan:
        raise SystemExit(
            f"Tidak ada citra uji V1 (01_Indoor, 02_Outdoor) di {root_uji}; penjaga kebocoran "
            "tidak bisa dijalankan. Periksa --root-uji."
        )
    return {sha1_berkas(img): img for img, _ in pasangan}


def tumpang_tindih(
    citra_latih, hash_citra_uji: dict[str, Path]
) -> list[tuple[Path, Path]]:
    """Pasangan (citra latih, citra uji) yang isinya identik."""
    return [
        (p, hash_citra_uji[h])
        for p in citra_latih
        if (h := sha1_berkas(p)) in hash_citra_uji
    ]


def nama_sama(citra_latih, hash_citra_uji: dict[str, Path]) -> list[Path]:
    """Citra latih yang nama berkasnya sama dengan citra uji; menangkap salinan yang isinya berubah."""
    nama_uji = {p.name.lower() for p in hash_citra_uji.values()}
    return [p for p in citra_latih if Path(p).name.lower() in nama_uji]


def tolak_bila_bocor(citra_latih, hash_citra_uji: dict[str, Path]) -> None:
    sama = tumpang_tindih(citra_latih, hash_citra_uji)
    if sama:
        contoh = "; ".join(f"{a} = {b}" for a, b in sama[:3])
        raise SystemExit(
            f"{len(sama)} citra latih identik dengan citra uji V1 (contoh: {contoh}). "
            "Hapus salinan itu dari sumber latih; kalibrasi tidak dijalankan."
        )
    senama = nama_sama(citra_latih, hash_citra_uji)
    if senama:
        raise SystemExit(
            f"{len(senama)} citra latih bernama sama dengan citra uji V1 walau isinya berbeda "
            f"(contoh: {senama[0]}). Kemungkinan salinan yang disimpan ulang; kalibrasi tidak dijalankan."
        )


def daftar_afewva(root, maks: int, seed: int = 0) -> list[tuple[Path, np.ndarray, str]]:
    """(frame, landmark (68, 2), aktor): satu frame tengah per klip, bergiliran antaraktor.

    Frame berurutan dalam satu klip hampir identik, jadi satu frame per klip menjaga sampel tetap
    beragam. AFEW-VA punya 600 klip, sehingga ``maks`` di atas 600 tidak menambah frame.
    """
    root = Path(root)
    per_aktor: dict[str, list[tuple[Path, np.ndarray]]] = defaultdict(list)
    # Tata letak AFEW-VA: <kelompok>/<klip>/<klip>.json, frame <nnnnn>.png di folder yang sama.
    for js in sorted(root.glob("*/*/*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        frames = d.get("frames") or {}
        kunci = sorted(k for k, v in frames.items() if v.get("landmarks"))
        if not kunci:
            continue
        k = kunci[len(kunci) // 2]
        lm = np.asarray(frames[k]["landmarks"], dtype=np.float64)
        if lm.shape != (68, 2):
            raise SystemExit(
                f"{js} frame {k}: landmark {lm.shape}, diharapkan (68, 2)."
            )
        img = next(
            (
                js.parent / f"{k}{e}"
                for e in EKSTENSI_CITRA
                if (js.parent / f"{k}{e}").exists()
            ),
            None,
        )
        if img is None:
            continue
        per_aktor[str(d.get("actor", js.parent.name))].append((img, lm))
    rng = random.Random(seed)
    aktor = sorted(per_aktor)
    rng.shuffle(aktor)
    for a in aktor:
        rng.shuffle(per_aktor[a])
    out = []
    while len(out) < maks and any(per_aktor[a] for a in aktor):
        for a in aktor:
            if per_aktor[a] and len(out) < maks:
                img, lm = per_aktor[a].pop()
                out.append((img, lm, a))
    return out


def _ke_ltrb(x, y, w, h) -> tuple[float, float, float, float]:
    return (float(x), float(y), float(x + w), float(y + h))


def _pusat_ukuran(b) -> tuple[float, float, float, float]:
    kiri, atas, kanan, bawah = b
    return ((kiri + kanan) / 2, (atas + bawah) / 2, kanan - kiri, bawah - atas)


def kotak_cocok(kandidat: list, gt_kotak) -> tuple | None:
    """Kotak dengan IoU tertinggi terhadap kotak anotasi, bila IoU >= IOU_MIN."""
    terbaik, nilai = None, IOU_MIN
    for b in kandidat:
        v = iou(b, gt_kotak)
        if v >= nilai:
            terbaik, nilai = b, v
    return terbaik


def pasang(pasangan: list[tuple[tuple, tuple]]) -> dict:
    """Median parameter dari pasangan (kotak_yunet, kotak_dlib) dalam format (l, t, r, b)."""
    if len(pasangan) < 20:
        raise ValueError(
            f"Hanya {len(pasangan)} pasangan kotak; butuh minimal 20. "
            "Tambah gambar latih atau periksa detektor."
        )
    nilai = {k: [] for k in KUNCI}
    for yu, dl in pasangan:
        ycx, ycy, yw, yh = _pusat_ukuran(yu)
        dcx, dcy, dw, dh = _pusat_ukuran(dl)
        if yw <= 0 or yh <= 0:
            continue
        nilai["dx"].append((dcx - ycx) / yw)
        nilai["dy"].append((dcy - ycy) / yh)
        nilai["sw"].append(dw / yw)
        nilai["sh"].append(dh / yh)
    hasil = {"n_pasangan": len(nilai["dx"])}
    for k, v in nilai.items():
        a = np.asarray(v)
        q1, q3 = np.percentile(a, [25, 75])
        hasil[k] = float(np.median(a))
        hasil[f"{k}_iqr"] = [float(q1), float(q3)]
    return hasil


def terapkan(kotak_yunet, param: dict) -> tuple[float, float, float, float]:
    """Kotak YuNet (l, t, r, b) -> kotak bergaya HOG dlib (l, t, r, b)."""
    cx, cy, w, h = _pusat_ukuran(kotak_yunet)
    cx, cy = cx + param["dx"] * w, cy + param["dy"] * h
    w, h = param["sw"] * w, param["sh"] * h
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def baca_kalibrasi(path) -> dict:
    param = json.loads(Path(path).read_text(encoding="utf-8"))
    if str(param.get("status", "")).startswith("tidak sah"):
        raise ValueError(
            f"{path} ditandai '{param['status']}'. Jalankan ulang v1_kalibrasi_yunet dengan "
            "sumber yang terpisah dari data uji."
        )
    hilang = [k for k in KUNCI if k not in param]
    if hilang:
        raise ValueError(
            f"{path}: kunci {hilang} tidak ada. Jalankan ulang v1_kalibrasi_yunet."
        )
    return param


def tandai_tidak_sah(path, alasan: str = STATUS_TIDAK_SAH) -> dict:
    """Tambah field status pada berkas kalibrasi lama tanpa mengubah parameternya."""
    path = Path(path)
    param = json.loads(path.read_text(encoding="utf-8"))
    param["status"] = alasan
    tulis_json(path, param)
    return param


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--sumber", choices=("300w", "afewva"), default="afewva")
    ap.add_argument(
        "--latih-root", help="bawaan: w300 atau afew_va dari paths.local.yaml"
    )
    ap.add_argument(
        "--root-uji",
        default=bawaan("w300"),
        help="folder berisi 01_Indoor dan 02_Outdoor",
    )
    ap.add_argument("--keluaran")
    ap.add_argument(
        "--dlib-model",
        default=bawaan("models", "shape_predictor_68_face_landmarks.dat"),
    )
    ap.add_argument(
        "--yunet-model", default=bawaan("models", "face_detection_yunet_2023mar.onnx")
    )
    ap.add_argument(
        "--maks", type=int, default=1000, help="jumlah citra latih paling banyak"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--tandai-tidak-sah",
        metavar="JSON",
        help="tandai berkas kalibrasi lama lalu keluar",
    )
    args = ap.parse_args()

    if args.tandai_tidak_sah:
        print(tandai_tidak_sah(args.tandai_tidak_sah)["status"])
        return
    latih_root = args.latih_root or bawaan(
        "w300" if args.sumber == "300w" else "afew_va"
    )
    keluaran = args.keluaran or bawaan("runs", f"v1_kalibrasi_{args.sumber}")
    kosong = [
        n
        for n, v in (
            ("--latih-root", latih_root),
            ("--root-uji", args.root_uji),
            ("--keluaran", keluaran),
            ("--dlib-model", args.dlib_model),
            ("--yunet-model", args.yunet_model),
        )
        if not v
    ]
    if kosong:
        raise SystemExit(f"Isi {', '.join(kosong)} atau buat config/paths.local.yaml.")

    if args.sumber == "300w":
        daftar = [(img, baca_pts(pts), None) for img, pts in daftar_latih(latih_root)]
        if args.maks and args.maks < len(daftar):
            daftar = random.Random(args.seed).sample(daftar, args.maks)
    else:
        daftar = daftar_afewva(latih_root, args.maks, args.seed)
    if not daftar:
        raise SystemExit(f"Tidak ada citra latih beranotasi di {latih_root}.")
    tolak_bila_bocor([img for img, _, _ in daftar], hash_uji(args.root_uji))

    import cv2
    import dlib

    folder = pastikan_di_luar_repo(keluaran)
    det = dlib.get_frontal_face_detector()
    yunet = cv2.FaceDetectorYN.create(args.yunet_model, "", (320, 320), 0.6, 0.3, 5000)
    pasangan, n_tanpa = [], 0
    for img, lm, _ in daftar:
        bgr = cv2.imread(str(img))
        if bgr is None:
            raise SystemExit(f"Gambar tidak terbaca: {img}")
        gt = kotak(lm)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        dl = [(r.left(), r.top(), r.right(), r.bottom()) for r in det(rgb, 1)]
        h, w = bgr.shape[:2]
        yunet.setInputSize((w, h))
        _, faces = yunet.detect(bgr)
        yu = [] if faces is None else [_ke_ltrb(*f[:4]) for f in faces]
        b_dl, b_yu = kotak_cocok(dl, gt), kotak_cocok(yu, gt)
        if b_dl is None or b_yu is None:
            n_tanpa += 1
            continue
        pasangan.append((b_yu, b_dl))
        del bgr, rgb

    param = pasang(pasangan)
    sumber = {
        "300w": "300-W bagian latih (lfpw/trainset, helen/trainset, afw)",
        "afewva": "AFEW-VA, satu frame tengah per klip",
    }[args.sumber]
    param.update(
        {
            "status": "sah, sha1 citra latih tidak ada yang sama dengan citra uji V1",
            "sumber": sumber,
            "n_gambar": len(daftar),
            "n_aktor": len({a for _, _, a in daftar if a is not None}) or None,
            "n_tanpa_pasangan": n_tanpa,
            "seed": args.seed,
            "lingkungan": info_lingkungan(),
        }
    )
    tulis_json(folder / "kalibrasi_yunet_dlib.json", param)
    print({k: param[k] for k in ("n_pasangan", "n_gambar", *KUNCI)})


if __name__ == "__main__":
    main()
