"""Training script untuk STC-rPPG.

Menjalankan training end-to-end: memuat data lewat UBFCrPPGDataset (split
per-subjek 8:2), melatih model STCrPPG dengan STCHybridLoss, mengevaluasi
error HR (MAE/RMSE) tiap epoch lewat rPPGProcessor, dan menyimpan checkpoint.

Cara pakai (dijalankan sebagai modul dari root repo, bukan langsung
`python train.py`, supaya relative import `.fsfe`, `.stfe`, dst berfungsi):

    python -m models.stc_rppg.train --config models/stc_rppg/config.yaml

Tanpa --config, berkas config.yaml di folder ini yang dipakai. Pita HR tidak
diatur lewat config; nilainya di constants.HR_BAND_HZ.
"""
import csv
import os
import sys
import glob
import re
import shutil
import time
import argparse
import importlib.util
import math

import numpy as np
import yaml
import torch
from torch.utils.data import DataLoader

try:
    # Mode normal: dijalankan sebagai modul package, mis.
    # `python -m stc_rppg.train` dari folder induk stc_rppg.
    from .model import STCrPPG
    from .loss import STCHybridLoss
    from .postprocessing import rPPGProcessor
    from .constants import HR_BAND_HZ
except ImportError:
    # Fallback: dijalankan langsung sebagai script (`python train.py`),
    # relative import gagal karena Python tidak tahu train.py ini bagian
    # dari package mana pun. Solusinya: deteksi nama package secara DINAMIS
    # dari nama folder tempat train.py berada -- jangan hardcode "stc_rppg",
    # karena platform seperti Kaggle bisa saja menaruh kode di folder
    # bernama lain (mis. "/kaggle/working/1/" kalau di-attach sebagai
    # dataset/utility script -> nama folder jadi "1", bukan "stc_rppg").
    _pkg_dir = os.path.dirname(os.path.abspath(__file__))
    _pkg_name = os.path.basename(_pkg_dir)
    _parent_dir = os.path.dirname(_pkg_dir)
    if _parent_dir not in sys.path:
        sys.path.insert(0, _parent_dir)
    try:
        STCrPPG = importlib.import_module(f"{_pkg_name}.model").STCrPPG
        STCHybridLoss = importlib.import_module(f"{_pkg_name}.loss").STCHybridLoss
        rPPGProcessor = importlib.import_module(f"{_pkg_name}.postprocessing").rPPGProcessor
        HR_BAND_HZ = importlib.import_module(f"{_pkg_name}.constants").HR_BAND_HZ
    except ImportError as e:
        raise ImportError(
            f"Gagal mengimpor modul model dari package '{_pkg_name}' "
            f"(folder: {_pkg_dir}).\n"
            f"Pastikan folder ini berisi __init__.py, model.py, loss.py, "
            f"dan postprocessing.py.\nError asli: {e}"
        ) from e


_LEGACY_BAND_KEYS = (("loss", "freq_low"), ("loss", "freq_high"),
                     ("postprocessing", "lowcut"), ("postprocessing", "highcut"))


# Kunci config bagian loss -> argumen STCHybridLoss.
_LOSS_KEYS = (("freq_loss", "freq_loss"), ("softargmax_tau", "tau"), ("n_fft", "n_fft"))


def check_no_legacy_band_keys(cfg):
    """Tolak config yang masih menulis pita HR sendiri.

    Pita HR hanya didefinisikan di constants.HR_BAND_HZ. Config lama yang
    masih memuat freq_low/freq_high/lowcut/highcut dihentikan dengan pesan
    jelas, daripada nilainya diabaikan tanpa pemberitahuan.
    """
    found = [f"{sec}.{key}" for sec, key in _LEGACY_BAND_KEYS
             if key in (cfg.get(sec) or {})]
    if found:
        raise ValueError(
            "Config memuat kunci pita HR lama: " + ", ".join(found)
            + f". Hapus kunci itu; pita HR ditetapkan di "
            f"models/stc_rppg/constants.py (HR_BAND_HZ = {HR_BAND_HZ})."
        )


def muat_checkpoint(path, device):
    """Muat checkpoint pelatihan tanpa menjalankan kode pickle (ISU-106).

    Checkpoint repo ini hanya berisi tensor, state optimizer, dan config YAML, jadi
    weights_only=True cukup. Berkas yang memuat objek lain ditolak dengan UnpicklingError.
    """
    return torch.load(path, map_location=device, weights_only=True)


def load_config(path):
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    check_no_legacy_band_keys(cfg)
    return cfg


def build_criterion(cfg):
    """STCHybridLoss dari config. Kunci opsional bagian loss diteruskan apa adanya;
    nilai bawaannya hanya ditulis di STCHybridLoss."""
    loss_cfg = cfg.get("loss") or {}
    loss_kw = {arg: loss_cfg[key] for key, arg in _LOSS_KEYS if key in loss_cfg}
    return STCHybridLoss(
        lambda_weight=(cfg.get("training") or {}).get("lambda_weight", 0.5),
        fps=loss_cfg.get("fps", 30.0),
        low=HR_BAND_HZ[0],
        high=HR_BAND_HZ[1],
        **loss_kw,
    )


def load_module_from_path(module_name, file_path):
    """Import modul Python dari path file secara langsung, tanpa perlu
    modul tsb berada di sys.path atau jadi bagian dari package manapun.
    Dipakai untuk mengimpor dataset_ubfc_loader.py yang letaknya di luar
    package stc_rppg (mis. di data/loaders/)."""
    file_path = os.path.abspath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Tidak menemukan loader module di: {file_path}\n"
            f"Cek field 'data.loader_module_path' di config.yaml -- path "
            f"tsb dihitung relatif terhadap file train.py ini."
        )
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def find_latest_checkpoint(ckpt_dir):
    """Cari epoch_XXX.pt dengan nomor epoch terbesar di ckpt_dir.
    Kembalikan None kalau tidak ada checkpoint sama sekali."""
    candidates = glob.glob(os.path.join(ckpt_dir, "epoch_*.pt"))
    if not candidates:
        return None
    def epoch_num(path):
        m = re.search(r"epoch_(\d+)\.pt$", os.path.basename(path))
        return int(m.group(1)) if m else -1
    return max(candidates, key=epoch_num)


def zip_checkpoints(ckpt_dir):
    """Kompres seluruh isi ckpt_dir jadi satu .zip di folder induknya.

    Berguna di Kaggle/Colab supaya tidak perlu download file .pt satu-satu
    lewat panel Output -- cukup satu file zip. Tidak melakukan apa pun kalau
    folder kosong (mis. training terhenti sebelum checkpoint pertama
    tersimpan).
    """
    if not os.path.isdir(ckpt_dir) or not os.listdir(ckpt_dir):
        print(f"Tidak ada isi di {ckpt_dir} untuk di-zip, dilewati.")
        return None
    archive_base = ckpt_dir.rstrip("/\\") + "_archive"
    zip_path = shutil.make_archive(archive_base, "zip", ckpt_dir)
    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"\nCheckpoint dikompres ke: {zip_path} ({size_mb:.1f} MB)")
    print("Download lewat panel 'Output' di sisi kanan notebook "
          "(Kaggle) atau tab Files (Colab).")
    return zip_path


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


HISTORY_FILE = "riwayat_pelatihan.csv"
HISTORY_FIELDS = ("epoch", "lr", "freq_loss",
                  "train_loss", "train_loss_time", "train_loss_freq",
                  "val_loss", "val_loss_time", "val_loss_freq", "val_hr_mae", "val_hr_rmse")


def append_history_csv(path, row):
    """Tambah satu baris riwayat per epoch; header ditulis bila berkas belum ada.

    L_time dan L_freq dicatat terpisah (ISU-064) agar skala keduanya dapat
    dibandingkan dari kurva pelatihan. Satuan L_freq mengikuti freq_loss:
    bpm untuk mae_hr, tanpa satuan untuk kl_psd.
    """
    baru = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        if baru:
            w.writeheader()
        w.writerow(row)


def check_resume_lr(optimizer, cfg, resume_path):
    """Tolak melanjutkan checkpoint yang dilatih dengan lr berbeda dari config.

    optimizer.load_state_dict() ikut memulihkan lr lama dari checkpoint, sehingga
    perubahan training.lr di config (ISU-024) diam-diam tidak berlaku. Kurva
    pelatihan dari checkpoint seperti itu juga tidak sah untuk dibandingkan.
    """
    lr_cfg = float(cfg["training"]["lr"])
    lr_ckpt = sorted({float(g["lr"]) for g in optimizer.param_groups})
    if any(not math.isclose(v, lr_cfg, rel_tol=1e-9) for v in lr_ckpt):
        raise ValueError(
            f"Checkpoint {resume_path} dilatih dengan lr {lr_ckpt}, sedangkan config "
            f"training.lr = {lr_cfg}. Mulai dari awal (resume: null atau folder "
            f"checkpoint baru) agar lr dari config dipakai."
        )


def build_optimizer(model, cfg):
    name = cfg["training"].get("optimizer", "adadelta").lower()
    lr = cfg["training"]["lr"]
    if name == "adadelta":
        return torch.optim.Adadelta(model.parameters(), lr=lr)
    elif name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    elif name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Optimizer '{name}' tidak dikenali (pilih: adadelta/adam/sgd)")


def make_dataloader(loader_mod, cfg, subject_ids, shuffle):
    dcfg = cfg["data"]
    dataset = loader_mod.UBFCrPPGDataset(
        prepared_dir=dcfg["prepared_dir"],
        clip_len=dcfg["clip_len"],
        stride=dcfg["stride"],
        normalize_target=True,
        subject_ids=subject_ids,
    )
    num_workers = dcfg.get("num_workers", 0)
    persistent = dcfg.get("persistent_workers", False) and num_workers > 0
    return DataLoader(
        dataset,
        batch_size=dcfg["batch_size"],
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=persistent,
        pin_memory=dcfg.get("pin_memory", False),
    ), dataset


@torch.no_grad()
def evaluate(model, loader, criterion, processor, device, use_amp=False):
    """Kembalikan dict berisi loss rata-rata dan MAE/RMSE HR (bpm).

    HR dihitung dari sinyal prediksi vs sinyal target (keduanya sudah
    ternormalisasi per-klip) lewat FFT band-pass. Karena estimasi frekuensi
    dominan tidak terpengaruh skala amplitudo, ini metrik yang valid untuk
    membandingkan HR walau sinyal tidak dalam satuan fisik aslinya.
    """
    model.eval()
    total_loss, total_time, total_freq, n_batches = 0.0, 0.0, 0.0, 0
    abs_errors = []

    for vclip, pclip in loader:
        vclip = vclip.to(device, non_blocking=True)
        pclip = pclip.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(vclip)
            loss, loss_time, loss_freq = criterion(pred, pclip)

        total_loss += loss.item()
        total_time += loss_time.item()
        total_freq += loss_freq.item()
        n_batches += 1

        pred_np = pred.detach().float().cpu().numpy()
        gt_np = pclip.detach().float().cpu().numpy()
        for b in range(pred_np.shape[0]):
            pred_bpm = processor.estimate_bpm(pred_np[b])
            gt_bpm = processor.estimate_bpm(gt_np[b])
            abs_errors.append(abs(pred_bpm - gt_bpm))

    abs_errors = np.asarray(abs_errors) if abs_errors else np.array([0.0])
    return {
        "loss": total_loss / max(n_batches, 1),
        "loss_time": total_time / max(n_batches, 1),
        "loss_freq": total_freq / max(n_batches, 1),
        "hr_mae": float(np.mean(abs_errors)),
        "hr_rmse": float(np.sqrt(np.mean(abs_errors ** 2))),
    }


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip_norm,
                     log_every, epoch, scaler=None):
    model.train()
    running_loss, running_time, running_freq = 0.0, 0.0, 0.0
    data_time_acc, compute_time_acc = 0.0, 0.0
    use_amp = scaler is not None and scaler.is_enabled()

    t_prev = time.time()
    for step, (vclip, pclip) in enumerate(loader):
        t_data_done = time.time()
        data_time_acc += t_data_done - t_prev

        vclip = vclip.to(device, non_blocking=True)
        pclip = pclip.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.autocast(device_type=device.type, enabled=use_amp):
            pred = model(vclip)
            loss, loss_time, loss_freq = criterion(pred, pclip)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize()  # supaya timing compute akurat (GPU async)
        t_compute_done = time.time()
        compute_time_acc += t_compute_done - t_data_done

        running_loss += loss.item()
        running_time += loss_time.item()
        running_freq += loss_freq.item()

        if (step + 1) % log_every == 0:
            total = data_time_acc + compute_time_acc
            data_pct = 100 * data_time_acc / max(total, 1e-9)
            print(f"  [epoch {epoch}] step {step + 1}/{len(loader)} "
                  f"loss={loss.item():.4f} (time={loss_time.item():.4f}, "
                  f"freq={loss_freq.item():.4f}) | "
                  f"total={total:.1f}s (data={data_time_acc:.1f}s [{data_pct:.0f}%], "
                  f"compute={compute_time_acc:.1f}s)")
            data_time_acc, compute_time_acc = 0.0, 0.0

        t_prev = time.time()

    n = len(loader)
    return {
        "loss": running_loss / n,
        "loss_time": running_time / n,
        "loss_freq": running_freq / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    ap.add_argument("--resume", default=None,
                     help="Path checkpoint spesifik, atau 'auto' untuk otomatis "
                          "melanjutkan dari epoch_XXX.pt terbesar di checkpoint_dir. "
                          "Override nilai training.resume di config.yaml kalau diisi.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["data"].get("seed", 42))

    device_name = cfg["training"].get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and device.type == "cpu":
        print("Peringatan: CUDA diminta di config tapi tidak tersedia -> jatuh ke CPU.")
    print(f"Menggunakan device: {device}")

    # --- Muat loader dari luar package ---
    loader_rel_path = cfg["data"].get(
        "loader_module_path", "../data/loaders/dataset_ubfc_loader.py"
    )
    loader_abs_path = os.path.join(os.path.dirname(__file__), loader_rel_path)
    loader_mod = load_module_from_path("dataset_ubfc_loader", loader_abs_path)

    # --- Split subjek & dataset ---
    prepared_dir = cfg["data"]["prepared_dir"]
    train_ratio = cfg["data"].get("train_ratio", 0.8)
    seed = cfg["data"].get("seed", 42)
    train_ids, test_ids = loader_mod.split_subjects(prepared_dir, train_ratio=train_ratio, seed=seed)
    print(f"Subjek train: {len(train_ids)} | Subjek test: {len(test_ids)}")

    train_loader, train_set = make_dataloader(loader_mod, cfg, train_ids, shuffle=True)
    test_loader, test_set = make_dataloader(loader_mod, cfg, test_ids, shuffle=False)
    print(f"Klip train: {len(train_set)} | Klip test: {len(test_set)}")

    # --- Model, loss, optimizer ---
    mcfg = cfg["model"]
    model = STCrPPG().to(device)
    # NB: STCrPPG saat ini belum menerima parameter cdc_theta/channels dari
    # config secara langsung (constructor-nya masih hardcode default). Kalau
    # nanti mau dibuat konfigurable, cukup ubah signature STCrPPG.__init__.

    criterion = build_criterion(cfg)
    print(f"Rugi frekuensi: {criterion.freq_loss}"
          + (" (MAE HR, bpm)" if criterion.freq_loss == "mae_hr" else " (KL-PSD)"))

    optimizer = build_optimizer(model, cfg)

    use_amp = cfg["training"].get("mixed_precision", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if use_amp:
        print("Mixed precision (AMP) aktif -> mengurangi pemakaian VRAM secara signifikan.")

    processor = rPPGProcessor(
        fps=cfg["postprocessing"].get("fps", 30.0),
        lowcut=HR_BAND_HZ[0],
        highcut=HR_BAND_HZ[1],
        order=cfg["postprocessing"].get("order", 4),
    )

    # --- Checkpoint dir ---
    ckpt_dir = cfg["training"].get("checkpoint_dir", "checkpoints")
    ckpt_dir = os.path.join(os.path.dirname(__file__), ckpt_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    epochs = cfg["training"]["epochs"]
    save_every = cfg["training"].get("save_every", 5)
    log_every = cfg["training"].get("log_every", 20)
    grad_clip_norm = cfg["training"].get("grad_clip_norm")

    best_hr_mae = float("inf")
    start_epoch = 1
    history = []

    # --- Resume dari checkpoint (kalau diminta) ---
    resume_arg = args.resume if args.resume is not None else cfg["training"].get("resume")
    if resume_arg:
        resume_path = resume_arg
        if resume_arg == "auto":
            resume_path = find_latest_checkpoint(ckpt_dir)
            if resume_path is None:
                print(f"resume='auto' tapi tidak ada checkpoint di {ckpt_dir} -> mulai dari awal.")

        if resume_path and os.path.exists(resume_path):
            print(f"Melanjutkan dari checkpoint: {resume_path}")
            checkpoint = muat_checkpoint(resume_path, device)
            model.load_state_dict(checkpoint["model_state"])
            if "optimizer_state" in checkpoint and checkpoint["optimizer_state"] is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                check_resume_lr(optimizer, cfg, resume_path)
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_hr_mae = checkpoint.get(
                "best_hr_mae",
                checkpoint.get("val_stats", {}).get("hr_mae", float("inf")),
            )
            print(f"  Lanjut dari epoch {start_epoch}, best_hr_mae sejauh ini: "
                  f"{best_hr_mae:.2f} bpm")
        elif resume_path:
            print(f"Peringatan: resume diminta tapi file tidak ditemukan: "
                  f"{resume_path} -> mulai training dari awal (epoch 1).")

    if start_epoch > epochs:
        print(f"start_epoch ({start_epoch}) sudah melebihi total epochs ({epochs}) "
              f"di config -> tidak ada yang perlu dilatih lagi. Naikkan 'training.epochs' "
              f"kalau ingin melanjutkan training lebih jauh.")
        return history

    print(f"\nMulai training: epoch {start_epoch}-{epochs}, "
          f"optimizer={cfg['training'].get('optimizer')}, "
          f"lr={cfg['training']['lr']}, lambda={cfg['training'].get('lambda_weight')}\n")

    epoch = start_epoch - 1  # jaga-jaga: dipakai except KeyboardInterrupt kalau
                              # interrupt terjadi sebelum loop sempat iterasi
    zip_on_finish = cfg["training"].get("zip_checkpoints", True)

    try:
        for epoch in range(start_epoch, epochs + 1):
            t0 = time.time()
            train_stats = train_one_epoch(
                model, train_loader, criterion, optimizer, device,
                grad_clip_norm, log_every, epoch, scaler=scaler,
            )
            val_stats = evaluate(model, test_loader, criterion, processor, device, use_amp=use_amp)
            elapsed = time.time() - t0

            print(f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) | "
                  f"train_loss={train_stats['loss']:.4f} "
                  f"(time={train_stats['loss_time']:.4f}, freq={train_stats['loss_freq']:.4f}) | "
                  f"val_loss={val_stats['loss']:.4f} "
                  f"(time={val_stats['loss_time']:.4f}, freq={val_stats['loss_freq']:.4f}) | "
                  f"val_HR_MAE={val_stats['hr_mae']:.2f} bpm | "
                  f"val_HR_RMSE={val_stats['hr_rmse']:.2f} bpm")

            history.append({"epoch": epoch, **{f"train_{k}": v for k, v in train_stats.items()},
                             **{f"val_{k}": v for k, v in val_stats.items()}})
            append_history_csv(os.path.join(ckpt_dir, HISTORY_FILE), {
                "lr": optimizer.param_groups[0]["lr"],
                "freq_loss": criterion.freq_loss,
                **history[-1],
            })

            # simpan model terbaik berdasar HR MAE di test set (dicek dulu sebelum
            # checkpoint berkala, supaya best_hr_mae yang tersimpan selalu terbaru)
            if val_stats["hr_mae"] < best_hr_mae:
                best_hr_mae = val_stats["hr_mae"]
                best_path = os.path.join(ckpt_dir, "best.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": cfg,
                    "val_stats": val_stats,
                    "best_hr_mae": best_hr_mae,
                }, best_path)
                print(f"  Model terbaik baru (HR MAE={best_hr_mae:.2f} bpm) -> {best_path}")

            if epoch % save_every == 0 or epoch == epochs:
                ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "config": cfg,
                    "val_stats": val_stats,
                    "best_hr_mae": best_hr_mae,
                }, ckpt_path)
                print(f"  Checkpoint disimpan: {ckpt_path}")

        print(f"\nTraining selesai. Best HR MAE (test): {best_hr_mae:.2f} bpm")
        if zip_on_finish:
            zip_checkpoints(ckpt_dir)

    except KeyboardInterrupt:
        # Simpan checkpoint darurat begitu Ctrl+C / tombol stop ditekan,
        # sebelum proses benar-benar berhenti. `epoch` di sini adalah epoch
        # yang SEDANG berjalan saat interrupt terjadi -- disimpan sebagai
        # epoch-1 (belum genap selesai) supaya tidak menimpa penanda "epoch
        # X selesai" yang sebenarnya belum tercapai, dan supaya resume
        # nanti mengulang epoch yang terputus ini alih-alih melompatinya.
        emergency_path = os.path.join(ckpt_dir, "interrupted.pt")
        torch.save({
            "epoch": max(epoch - 1, start_epoch - 1),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
            "best_hr_mae": best_hr_mae,
        }, emergency_path)
        print(f"\nTraining dihentikan manual (KeyboardInterrupt). "
              f"Checkpoint darurat disimpan: {emergency_path}\n"
              f"Untuk lanjut, jalankan ulang dengan --resume "
              f"{emergency_path}")
        if zip_on_finish:
            zip_checkpoints(ckpt_dir)

    return history


if __name__ == "__main__":
    main()
