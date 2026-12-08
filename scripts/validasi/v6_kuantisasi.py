"""V6: ekspor ONNX dan kuantisasi untuk Jetson, diukur di CPU laptop.

ST-GCN b3 (bobot satu lipatan V2):
  * FP32: ``torch.onnx.export`` opset 17, sumbu batch dinamis;
  * FP16: bobot dikonversi ke float16 (onnxconverter-common), masukan dan keluaran tetap float32;
  * INT8: kuantisasi dinamis ONNX Runtime (bobot int8, aktivasi dikuantisasi saat jalan).
  Untuk tiap varian: ukuran berkas, ms per jendela (batch 1, CPU, median sesudah pemanasan),
  selisih keluaran maksimum terhadap FP32, dan CCC valensi-arousal pada data uji lipatan yang
  sama dengan bobotnya. CCC PyTorch dengan mask padding ikut dilaporkan sebagai acuan V2.

Graf ONNX tidak punya masukan mask. Hasilnya hanya sah untuk window penuh (T frame asli tanpa
padding), yaitu kondisi di cermin. Pada window berpadding, frame padding ikut dirata-rata dan
CCC turun (V6 sesi 17: 66,5% window uji fold 0 berpadding). ``--hanya-penuh`` membatasi
evaluasi ke window penuh; pada window itu PyTorch dengan mask, PyTorch tanpa mask, dan ONNX
FP32 harus sama. ``--lipatan 0 1 2 3 4`` mengekspor bobot tiap fold dan menggabungkan
prediksi uji semua fold (CCC gabungan), karena window penuh per fold sedikit.

STC-rPPG: belum dilatih, jadi hanya ekspor FP32 dan FP16 dengan bobot acak (seed 0) untuk
memeriksa graf, ukuran, waktu, dan selisih FP16 terhadap FP32. Tanpa INT8 dan tanpa metrik.

TensorRT tidak dibuat di sini; mesin .engine harus dibangun di Jetson dari berkas .onnx ini
(lihat MoodIn_Hardware/docs/runbook-jetson.md). Semua berkas .onnx tetap di luar repo.

    python -m scripts.validasi.v6_kuantisasi --keluaran D:/moodin_runs/v6_kuantisasi --lipatan 0
    python -m scripts.validasi.v6_kuantisasi --keluaran D:/moodin_runs/v6_penuh --lipatan 0 1 2 3 4 --hanya-penuh --tanpa-stcrppg
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from scripts.validasi._umum import (
    REPO,
    bawaan,
    info_lingkungan,
    pastikan_di_luar_repo,
    periksa_isi,
    tulis_json,
)

OPSET = 17


class _KeluaranVA(torch.nn.Module):
    """ST-GCN mengembalikan dict; ONNX butuh tensor."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)["va"]


def ekspor_fp32(model, contoh: torch.Tensor, path: Path, batch_dinamis: bool) -> None:
    import onnx

    torch.backends.mha.set_fastpath_enabled(False)
    sumbu = (
        {"masukan": {0: "batch"}, "keluaran": {0: "batch"}} if batch_dinamis else None
    )
    with torch.no_grad():
        torch.onnx.export(
            model,
            (contoh,),
            str(path),
            opset_version=OPSET,
            input_names=["masukan"],
            output_names=["keluaran"],
            do_constant_folding=True,
            dynamic_axes=sumbu,
        )
    onnx.checker.check_model(onnx.load(str(path)))


# Operasi yang dibiarkan float32 di STC-rPPG: konverter menulis keluaran Identity dan Cast di
# blok DiTAC sebagai float16 padahal CumSum sesudahnya meminta float, sehingga graf tidak bisa
# dimuat ONNX Runtime ("Type (tensor(float16)) ... does not match expected type").
BLOK_FP16_STCRPPG = ("CumSum", "Identity", "Cast")


def ke_fp16(src: Path, dst: Path, blok: tuple[str, ...] = ()) -> None:
    import onnx
    from onnxconverter_common import float16

    daftar = list(float16.DEFAULT_OP_BLOCK_LIST) + list(blok)
    m = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True, op_block_list=daftar)
    onnx.save(m, str(dst))


def ke_int8_dinamis(src: Path, dst: Path) -> None:
    """Kuantisasi dinamis 8 bit. Bobot uint8, karena ConvInteger di ONNX Runtime CPU tidak punya
    implementasi untuk bobot int8 (NOT_IMPLEMENTED pada ORT 1.18); ST-GCN sebagian besar Conv."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)


def jalan_bertahap(s, x: np.ndarray, potong: int = 16) -> np.ndarray:
    """Inferensi per potongan batch: satu batch penuh (160 jendela) memakan beberapa GB RAM di
    ONNX Runtime CPU dan membuat proses kehabisan memori."""
    return np.concatenate([s.run(None, {"masukan": x[i : i + potong]})[0] for i in range(0, len(x), potong)])


def sesi(path: Path):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads = (
        4  # Jetson Orin Nano punya 6 inti; 4 utas mendekati beban nyata
    )
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def ms_per_jalan(s, x: np.ndarray, ulang: int, pemanasan: int = 5) -> float:
    for _ in range(pemanasan):
        s.run(None, {"masukan": x})
    waktu = []
    for _ in range(ulang):
        t = time.perf_counter()
        s.run(None, {"masukan": x})
        waktu.append(1000 * (time.perf_counter() - t))
    return round(statistics.median(waktu), 3)


def data_uji_lipatan(manifest: str, T: int, lipatan: int, n_lipatan: int):
    """Masukan, mask, dan label VA jendela uji lipatan (pembagian sama dengan V2)."""
    from sklearn.model_selection import GroupKFold

    from data.loaders.affect_landmark_dataset import AffectLandmarkDataset

    ds = AffectLandmarkDataset(
        manifest, au_list=[], clip_len=T, return_frame_mask=True, max_filled=1.0
    )
    grup = np.array([it["subject"] for _, it, _ in ds.items])
    te = list(GroupKFold(n_splits=n_lipatan).split(np.zeros(len(ds)), groups=grup))[
        lipatan
    ][1]
    xs, ms, vas = [], [], []
    for i in te:
        x, va, has_va, _au, _aum, m = ds[int(i)]
        if float(has_va) > 0:
            xs.append(x.numpy())
            ms.append(m.numpy())
            vas.append(va.numpy())
    return np.stack(xs).astype(np.float32), np.stack(ms), np.stack(vas)


def ccc_va(t: np.ndarray, p: np.ndarray) -> dict:
    from evaluation.affect_metrics import ccc

    p = np.clip(p, -1, 1)
    return {
        "ccc_valensi": round(float(ccc(t[:, 0], p[:, 0])), 4),
        "ccc_arousal": round(float(ccc(t[:, 1], p[:, 1])), 4),
    }


def stgcn(args, folder: Path) -> dict:
    import yaml

    from models.st_gcn_graph_tran.train import build_model

    cfg = yaml.safe_load(
        (REPO / "models/st_gcn_graph_tran/config.yaml").read_text(encoding="utf-8")
    )
    cfg["model"]["head_type"] = "va"
    lipatan = args.lipatan if isinstance(args.lipatan, (list, tuple)) else [args.lipatan]
    hanya_penuh = bool(getattr(args, "hanya_penuh", False))
    varian = ("fp32", "fp16", "int8")
    kumpul = {k: [] for k in ("va", "mask", "tanpa_mask", *varian)}
    per_lipatan, ms, ukuran, berkas = [], {}, {}, {}
    n_semua = n_pad = 0
    for lip in lipatan:
        model = build_model(cfg)
        ck = torch.load(args.bobot.format(k=lip), map_location="cpu", weights_only=True)
        model.load_state_dict(ck.get("model", ck))
        model.eval()
        x, m, va = data_uji_lipatan(args.manifest, args.T, lip, args.n_lipatan)
        penuh = m.min(axis=1) >= 1
        n_semua += len(x)
        n_pad += int((~penuh).sum())
        if hanya_penuh:
            x, m, va = x[penuh], m[penuh], va[penuh]
        if len(x) == 0:
            per_lipatan.append({"lipatan": lip, "n_window": 0})
            continue
        with torch.no_grad():
            p_mask = model(torch.from_numpy(x), frame_mask=torch.from_numpy(m))["va"].numpy()
            p_tanpa = model(torch.from_numpy(x))["va"].numpy()
        path = {k: folder / f"stgcn_b3_T{args.T}_lipatan{lip}_{k}.onnx" for k in varian}
        ekspor_fp32(_KeluaranVA(model), torch.from_numpy(x[:1]), path["fp32"], batch_dinamis=True)
        ke_fp16(path["fp32"], path["fp16"])
        ke_int8_dinamis(path["fp32"], path["int8"])
        kumpul["va"].append(va)
        kumpul["mask"].append(p_mask)
        kumpul["tanpa_mask"].append(p_tanpa)
        for k, p in path.items():
            s = sesi(p)
            kumpul[k].append(jalan_bertahap(s, x))
            if k not in ms:
                ms[k] = ms_per_jalan(s, x[:1], args.ulang)
                ukuran[k] = round(p.stat().st_size / 1e6, 3)
                berkas[k] = p.name
        per_lipatan.append(
            {
                "lipatan": lip,
                "n_window": int(len(x)),
                "bobot": Path(args.bobot.format(k=lip)).name,
                **{f"fp32_{c}": v for c, v in ccc_va(va, kumpul["fp32"][-1]).items()},
            }
        )
    if not kumpul["va"]:
        raise SystemExit("Tidak ada window uji setelah penyaringan.")
    va = np.concatenate(kumpul["va"])
    gab = {k: np.concatenate(v) for k, v in kumpul.items() if k != "va"}
    hasil = {
        "hanya_window_penuh": hanya_penuh,
        "n_window_uji": int(len(va)),
        "n_window_uji_sebelum_saring": n_semua,
        "persen_window_berpadding_sebelum_saring": round(100 * n_pad / max(n_semua, 1), 1),
        "pytorch_mask_padding": {**ccc_va(va, gab["mask"]), "catatan": "acuan V2, memakai mask padding"},
        "pytorch_tanpa_mask": {
            **ccc_va(va, gab["tanpa_mask"]),
            "catatan": "graf sama dengan ONNX; frame padding ikut dirata-rata",
        },
        "selisih_maks_mask_vs_tanpa_mask": round(float(np.abs(gab["mask"] - gab["tanpa_mask"]).max()), 6),
        "selisih_maks_onnx_fp32_vs_pytorch_tanpa_mask": round(
            float(np.abs(gab["fp32"] - gab["tanpa_mask"]).max()), 6
        ),
    }
    for k in varian:
        hasil[k] = {
            "berkas": berkas.get(k),
            "ukuran_mb": ukuran.get(k),
            "ms_cpu_batch1_median": ms.get(k),
            **ccc_va(va, gab[k]),
        }
    for k in ("fp16", "int8"):
        hasil[k]["selisih_maks_vs_fp32"] = round(float(np.abs(gab[k] - gab["fp32"]).max()), 5)
        hasil[k]["selisih_rerata_vs_fp32"] = round(float(np.abs(gab[k] - gab["fp32"]).mean()), 6)
        hasil[k]["delta_ccc_valensi_vs_fp32"] = round(hasil[k]["ccc_valensi"] - hasil["fp32"]["ccc_valensi"], 4)
        hasil[k]["delta_ccc_arousal_vs_fp32"] = round(hasil[k]["ccc_arousal"] - hasil["fp32"]["ccc_arousal"], 4)
    hasil["n_jendela_uji"] = hasil["n_window_uji"]  # nama lama, dipakai grafik dan uji
    hasil["lipatan"] = list(lipatan)
    hasil["per_lipatan"] = per_lipatan
    return hasil


def stcrppg(args, folder: Path) -> dict:
    from models.stc_rppg import STCrPPG

    torch.manual_seed(0)
    model = STCrPPG().eval()
    x = torch.randn(1, 3, 128, 128, 128)
    p32 = folder / "stcrppg_acak_fp32.onnx"
    p16 = folder / "stcrppg_acak_fp16.onnx"
    ekspor_fp32(model, x, p32, batch_dinamis=False)
    ke_fp16(p32, p16, BLOK_FP16_STCRPPG)
    hasil = {"catatan": "bobot acak (belum dilatih); hanya cek graf, ukuran, dan waktu"}
    s = sesi(p32)
    hasil["fp32"] = {
        "berkas": p32.name,
        "ukuran_mb": round(p32.stat().st_size / 1e6, 3),
        "ms_cpu_median": ms_per_jalan(s, x.numpy(), max(3, args.ulang // 20), pemanasan=1),
    }
    sesi(p16)  # cek graf FP16 bisa dimuat
    # Satu jalan FP16 di ONNX Runtime CPU untuk konvolusi 3D ini tidak selesai dalam 10 menit
    # di cloud, jadi waktu dan selisih FP16 hanya diukur di Jetson (TensorRT --fp16).
    hasil["fp16"] = {
        "berkas": p16.name,
        "ukuran_mb": round(p16.stat().st_size / 1e6, 3),
        "dimuat_onnxruntime": True,
        "ms_cpu_median": None,
        "catatan": "tidak diukur di CPU; ukur di Jetson",
    }
    return hasil


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--manifest", help="bawaan: <runs>/prepared/afew-va-T<T>/manifest.json"
    )
    ap.add_argument("--T", type=int, default=90)
    ap.add_argument("--lipatan", type=int, nargs="+", default=[0], help="satu atau beberapa fold")
    ap.add_argument("--n-lipatan", type=int, default=5)
    ap.add_argument(
        "--bobot",
        help="pola berkas bobot, {k} = nomor fold; bawaan: <runs>/v2_b3/T<T>/stgcn_va_T<T>_b3_lipatan{k}.pt",
    )
    ap.add_argument("--keluaran", help="bawaan: <runs>/v6_kuantisasi")
    ap.add_argument(
        "--ulang", type=int, default=200, help="jumlah pengukuran waktu ST-GCN"
    )
    ap.add_argument("--tanpa-stcrppg", action="store_true")
    ap.add_argument(
        "--hanya-penuh", action="store_true", help="evaluasi hanya window tanpa padding (kondisi di cermin)"
    )
    args = ap.parse_args()
    args.manifest = args.manifest or bawaan(
        "runs", "prepared", f"afew-va-T{args.T}", "manifest.json"
    )
    args.bobot = args.bobot or bawaan(
        "runs", "v2_b3", f"T{args.T}", f"stgcn_va_T{args.T}_b3_lipatan{{k}}.pt"
    )
    args.keluaran = args.keluaran or bawaan("runs", "v6_kuantisasi")
    periksa_isi(args, "manifest", "bobot", "keluaran")
    if "{k}" not in args.bobot and len(args.lipatan) > 1:
        ap.error("--bobot tanpa {k} hanya untuk satu fold")
    folder = pastikan_di_luar_repo(args.keluaran)
    lap = {
        "lingkungan": info_lingkungan(),
        "opset": OPSET,
        "stgcn_b3": stgcn(args, folder),
    }
    nama = "v6_kuantisasi_penuh.json" if args.hanya_penuh else "v6_kuantisasi.json"
    tulis_json(folder / nama, lap)  # simpan dulu: tahap STC-rPPG bisa lama
    if not args.tanpa_stcrppg:
        lap["stcrppg"] = stcrppg(args, folder)
    tulis_json(folder / nama, lap)
    print(lap)


if __name__ == "__main__":
    main()
