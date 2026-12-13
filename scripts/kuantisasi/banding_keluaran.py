"""Langkah 4: bandingkan keluaran model terkuantisasi dengan ONNX FP32 pada 100 masukan.

Dua subperintah:

``buat``
    Tulis ``--n`` masukan batch 1 (bawaan 100) ke ``masukan_000.bin`` ... sebagai float32
    mentah untuk ``trtexec --loadInputs``, plus ``masukan.npy`` untuk ONNX Runtime.
    ST-GCN: window landmark dari wajah sintetis layanan inferensi, dinormalisasi seperti
    saat inferensi. STC-rPPG: klip 3 x 128 x 128 x 128 sintetis (warna kulit dengan denyut
    50-150 bpm dan derau), bukan data peserta. Satu klip STC-rPPG = 25 MB, jadi 100 klip
    sekitar 2,5 GB.

``banding``
    Hitung acuan dengan ONNX Runtime CPU dari ONNX FP32, lalu bandingkan dengan kandidat:
    folder ``keluaran_NNN.json`` dari ``bangun_engine.sh`` (engine TensorRT), atau ONNX lain
    (``--onnx-kandidat``, misalnya FP16 atau INT8 dinamis di ONNX Runtime). Tulis JSON sesuai
    ``skema_hasil.json``.

Metrik:

* ``selisih_maks``, ``selisih_mean``: selisih absolut keluaran terhadap FP32;
* ST-GCN: CCC keluaran kandidat terhadap keluaran FP32 per dimensi (valence, arousal) dan
  ``delta_ccc`` = 1 - CCC. Ini kesetiaan terhadap FP32, bukan akurasi terhadap label;
  akurasi terhadap label tetap dari V6 (window penuh AFEW-VA);
* STC-rPPG: selisih HR (bpm) antara sinyal kandidat dan FP32 per klip.

    python -m scripts.kuantisasi.banding_keluaran buat --model stcrppg --keluaran ~/moodin_runs/kuantisasi/masukan_stcrppg
    python -m scripts.kuantisasi.banding_keluaran banding --model stcrppg \
        --onnx-fp32 stcrppg_fp32.onnx --masukan ~/moodin_runs/kuantisasi/masukan_stcrppg \
        --trt ~/moodin_runs/kuantisasi/keluaran_stcrppg_fp16 --presisi fp16_trt \
        --keluaran ~/moodin_runs/kuantisasi/banding_stcrppg_fp16.json
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BENTUK = {"stgcn": (1, 2, 90, 68), "stcrppg": (1, 3, 128, 128, 128)}


def ccc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    va, vb = a.var(), b.var()
    pembagi = va + vb + (a.mean() - b.mean()) ** 2
    if pembagi <= 0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(2 * np.cov(a, b, bias=True)[0, 1] / pembagi)


def masukan_stgcn(n: int, seed: int) -> np.ndarray:
    from data.preprocessing.affect_windows import normalize_landmarks_seq
    from layanan.inferensi import SumberWajahSimulasi

    rng = np.random.default_rng(seed)
    sumber = SumberWajahSimulasi(seed=seed)
    out = []
    for _ in range(n):
        seq = np.stack([sumber.frame(t / 30.0)[0] for t in range(90)])
        seq = seq * rng.uniform(0.8, 1.2) + rng.normal(0, 2.0, seq.shape)
        out.append(normalize_landmarks_seq(seq).transpose(2, 0, 1)[None])
    return np.ascontiguousarray(np.concatenate(out), np.float32)


def klip_stcrppg(rng) -> np.ndarray:
    t = np.arange(128) / 30.0
    f = rng.uniform(50, 150) / 60.0
    denyut = np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    dasar = np.array([0.62, 0.45, 0.38])[:, None] + rng.normal(0, 0.03, (3, 1))
    amp = np.array([0.004, 0.008, 0.003])[:, None]
    warna = (dasar + amp * denyut[None]).astype(np.float32)  # (3, 128)
    x = np.broadcast_to(warna[:, :, None, None], (3, 128, 128, 128)).copy()
    x += rng.normal(0, 0.01, x.shape).astype(np.float32)
    return np.clip(x, 0, 1)[None]


def tulis_masukan(model: str, folder: Path, n: int, seed: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    if model == "stgcn":
        semua = masukan_stgcn(n, seed)
        np.save(folder / "masukan.npy", semua)
        for i, x in enumerate(semua):
            np.ascontiguousarray(x[None], np.float32).tofile(
                folder / f"masukan_{i:03d}.bin"
            )
    else:
        for i in range(n):
            klip_stcrppg(rng).astype(np.float32).tofile(folder / f"masukan_{i:03d}.bin")
    (folder / "masukan.json").write_text(
        json.dumps({"model": model, "n": n, "seed": seed, "bentuk": BENTUK[model]}),
        encoding="utf-8",
    )


def baca_masukan(folder: Path, model: str) -> list[np.ndarray]:
    berkas = sorted(folder.glob("masukan_*.bin"))
    return [np.fromfile(p, np.float32).reshape(BENTUK[model]) for p in berkas]


def baca_trtexec(path: Path) -> np.ndarray:
    data = json.loads(path.read_text())
    item = data[0] if isinstance(data, list) else data
    return np.asarray(item["values"], np.float64)


def jalan_onnx(path: str, xs: list[np.ndarray]) -> np.ndarray:
    import onnxruntime as ort

    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    nama = s.get_inputs()[0].name
    return np.stack(
        [s.run(None, {nama: x})[0].reshape(-1).astype(np.float64) for x in xs]
    )


def hr_bpm(sinyal: np.ndarray, fs: float = 30.0) -> float:
    from models.stc_rppg.constants import HR_BAND_HZ

    x = sinyal - sinyal.mean()
    n = 4096
    f = np.fft.rfftfreq(n, 1 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(x.size), n)) ** 2
    m = (f >= HR_BAND_HZ[0]) & (f <= HR_BAND_HZ[1])
    return float(60.0 * f[m][np.argmax(p[m])])


def bandingkan(model: str, acuan: np.ndarray, kandidat: np.ndarray) -> dict:
    if acuan.shape != kandidat.shape:
        raise ValueError(
            f"bentuk keluaran berbeda: acuan {acuan.shape}, kandidat {kandidat.shape}"
        )
    d = np.abs(acuan - kandidat)
    out = {
        "n_masukan": int(acuan.shape[0]),
        "selisih_maks": float(d.max()),
        "selisih_mean": float(d.mean()),
    }
    if model == "stgcn":
        c = [ccc(kandidat[:, k], acuan[:, k]) for k in range(acuan.shape[1])]
        out["ccc_terhadap_fp32"] = {"valence": c[0], "arousal": c[1]}
        out["delta_ccc"] = {"valence": 1 - c[0], "arousal": 1 - c[1]}
    else:
        dh = np.array([abs(hr_bpm(a) - hr_bpm(b)) for a, b in zip(acuan, kandidat)])
        out["delta_hr_bpm"] = {"maks": float(dh.max()), "mean": float(dh.mean())}
    return out


def main(argv=None):
    import hashlib

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="perintah", required=True)
    b = sub.add_parser("buat")
    b.add_argument("--model", choices=tuple(BENTUK), required=True)
    b.add_argument("--keluaran", required=True, type=Path)
    b.add_argument("--n", type=int, default=100)
    b.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("banding")
    c.add_argument("--model", choices=tuple(BENTUK), required=True)
    c.add_argument("--onnx-fp32", required=True)
    c.add_argument("--masukan", required=True, type=Path)
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--trt", type=Path, help="folder keluaran_NNN.json dari bangun_engine.sh"
    )
    g.add_argument("--onnx-kandidat", help="ONNX FP16 atau INT8 untuk ONNX Runtime")
    c.add_argument(
        "--presisi",
        required=True,
        help="label, misalnya fp16_trt, fp32_trt, fp16_ort, int8_ort",
    )
    c.add_argument("--engine", help="berkas engine (dicatat SHA-256-nya)")
    c.add_argument("--keluaran", required=True, type=Path)
    a = ap.parse_args(argv)
    if a.perintah == "buat":
        tulis_masukan(a.model, a.keluaran, a.n, a.seed)
        print(f"{a.n} masukan {a.model} ditulis ke {a.keluaran}")
        return None
    xs = baca_masukan(a.masukan, a.model)
    if not xs:
        raise SystemExit(f"tidak ada masukan_*.bin di {a.masukan}")
    t0 = time.perf_counter()
    acuan = jalan_onnx(a.onnx_fp32, xs)
    if a.trt:
        kand = np.stack(
            [
                baca_trtexec(a.trt / f"keluaran_{i:03d}.json").reshape(-1)
                for i in range(len(xs))
            ]
        )
        sumber = str(a.engine or a.trt)
    else:
        kand = jalan_onnx(a.onnx_kandidat, xs)
        sumber = a.onnx_kandidat

    def sha(p):
        return (
            hashlib.sha256(Path(p).read_bytes()).hexdigest()
            if p and Path(p).is_file()
            else None
        )

    hasil = {
        "versi_skema": 1,
        "model": a.model,
        "presisi": a.presisi,
        "onnx_fp32": a.onnx_fp32,
        "sha256_onnx_fp32": sha(a.onnx_fp32),
        "kandidat": sumber,
        "sha256_kandidat": sha(a.engine or a.onnx_kandidat),
        "masukan": "sintetis",
        "perangkat": platform.node(),
        "mesin": platform.machine(),
        "waktu_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detik_banding": round(time.perf_counter() - t0, 2),
        **bandingkan(a.model, acuan, kand),
    }
    a.keluaran.parent.mkdir(parents=True, exist_ok=True)
    a.keluaran.write_text(json.dumps(hasil, indent=1), encoding="utf-8")
    print(json.dumps(hasil, indent=1))
    return hasil


if __name__ == "__main__":
    main()
