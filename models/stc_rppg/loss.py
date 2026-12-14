"""Rugi hibrida STC-rPPG: domain waktu dan domain frekuensi.

Mengikuti Lin dkk. (2025, IEEE TIM, Persamaan 8-10) dan rancangan Pra-TA
(Fiksasi Tahap B0, Persamaan 3.9-3.12):

    L_time = 1 - Pearson(s_pre, s_gt)                         (3.9)
    L_freq = |HR_pre - HR_gt|  (bpm)                          (3.10)
    HR_pre = 60 * sum_k f_k * softmax(P_k / tau)               (3.11)
    L      = L_time + lambda * L_freq,  lambda = 0,5           (3.12)

Paper tidak menjelaskan cara HR_pre dihitung saat pelatihan. Persamaan 3.11
adalah rancangan Pra-TA: soft-argmax spektral agar MAE HR dapat diturunkan.
P_k adalah daya spektrum ternormalisasi (dibagi puncaknya) pada bin pita HR,
setelah jendela Hann dan zero-padding ke n_fft titik. HR_gt dihitung dari
sinyal acuan dengan estimator yang sama tanpa gradien, sehingga prediksi yang
identik dengan acuan memberi L_freq = 0.

Pilihan freq_loss="kl_psd" mempertahankan rugi versi GEMASTIK (divergensi KL
antardistribusi PSD) untuk perbandingan.

Satuan L_freq (``freq_satuan``, sesi 20, ISU-064 dan ISU-179): paper menulis L_freq sebagai
MAE HR dengan lambda 0,5 tanpa menyebut satuan HR. Dalam bpm, epoch pertama sesi 19 memberi
L_time sekitar 1,0 dan L_freq sekitar 24,6, sehingga suku frekuensi (0,5 x 24,6) sekitar 12 kali
suku waktu dan gradien didominasi HR. ``freq_satuan="hz"`` membagi selisih HR dengan 60 (bpm ke
Hz): L_freq menjadi sekitar 0,41 dan sebanding dengan L_time (rentang 0-2). Faktor 1/60 adalah
konversi satuan, bukan hasil penyetelan. Bawaan kelas tetap "bpm" agar perilaku lama tidak
berubah; config repo memakai "hz".

Pearson dihitung dalam float32 di luar autocast, dengan penyebut std_p * std_t + 1e-8.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constants import HR_BAND_HZ

FREQ_LOSSES = ("mae_hr", "kl_psd")
FREQ_SATUAN = {"bpm": 1.0, "hz": 1.0 / 60.0}
EPS_PEARSON = 1e-8


class STCHybridLoss(nn.Module):
    def __init__(self, lambda_weight=0.5, fps=30.0, low=HR_BAND_HZ[0], high=HR_BAND_HZ[1],
                 freq_loss="mae_hr", tau=0.05, n_fft=1024, freq_satuan="bpm"):
        super().__init__()
        if freq_loss not in FREQ_LOSSES:
            raise ValueError(f"freq_loss harus salah satu dari {FREQ_LOSSES}, bukan {freq_loss!r}.")
        if freq_satuan not in FREQ_SATUAN:
            raise ValueError(f"freq_satuan harus salah satu dari {tuple(FREQ_SATUAN)}, bukan {freq_satuan!r}.")
        if tau <= 0:
            raise ValueError(f"tau harus positif, bukan {tau}.")
        self.lambda_weight = lambda_weight
        self.fps = fps
        self.low = low
        self.high = high
        self.freq_loss = freq_loss
        self.tau = float(tau)
        self.n_fft = int(n_fft)
        self.freq_satuan = freq_satuan

    # ------------------------------------------------------------------
    # Domain frekuensi, pilihan "mae_hr" (bawaan)
    # ------------------------------------------------------------------
    def _band_spectrum(self, sig):
        """Daya spektrum pada pita HR setelah rerata dibuang, jendela Hann, dan zero-padding."""
        sig = sig.float()
        n = sig.shape[1]
        n_fft = max(self.n_fft, n)
        sig = sig - sig.mean(dim=1, keepdim=True)
        sig = sig * torch.hann_window(n, periodic=False, dtype=sig.dtype, device=sig.device)
        spec = torch.fft.rfft(sig, n=n_fft, dim=1)
        power = spec.real ** 2 + spec.imag ** 2
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.fps).to(sig.device)
        band = (freqs >= self.low) & (freqs <= self.high)
        if not bool(band.any()):
            raise ValueError(f"Tidak ada bin FFT pada pita {self.low}-{self.high} Hz.")
        return freqs[band], power[:, band]

    def soft_hr(self, sig):
        """HR terdiferensialkan (bpm) dengan soft-argmax spektral, Persamaan 3.11."""
        freqs, power = self._band_spectrum(sig)
        rel = power / power.amax(dim=1, keepdim=True).clamp_min(1e-12)
        weights = torch.softmax(rel / self.tau, dim=1)
        return 60.0 * (weights * freqs).sum(dim=1)

    # ------------------------------------------------------------------
    # Domain frekuensi, pilihan "kl_psd" (versi GEMASTIK, untuk perbandingan)
    # ------------------------------------------------------------------
    def _band_logpsd(self, sig):
        # 1. Pastikan input selalu berpresisi Float32 untuk kestabilan FFT
        sig = sig.float()
        n = sig.shape[1]

        # 2. Hitung RFFT
        fft = torch.fft.rfft(sig, dim=1)
        psd = (fft.real ** 2 + fft.imag ** 2)

        # 3. Batasi ke pita HR (bawaan constants.HR_BAND_HZ: 0,75-4,0 Hz atau 45-240 BPM)
        freqs = torch.fft.rfftfreq(n, d=1.0 / self.fps).to(sig.device)
        band = (freqs >= self.low) & (freqs <= self.high)
        psd = psd[:, band]

        # 4. Log Softmax langsung pada PSD yang dipotong
        return F.log_softmax(psd, dim=1)

    @staticmethod
    def pearson(predictions, targets):
        """Korelasi Pearson per sampel dalam float32; penyebut std_p * std_t + 1e-8.

        Sinyal datar (std 0) memberi korelasi 0, bukan NaN.
        """
        p = predictions.float() - predictions.float().mean(dim=1, keepdim=True)
        t = targets.float() - targets.float().mean(dim=1, keepdim=True)
        std_p = p.pow(2).mean(dim=1).sqrt()
        std_t = t.pow(2).mean(dim=1).sqrt()
        r = (p * t).mean(dim=1) / (std_p * std_t + EPS_PEARSON)
        return r.clamp(-1.0, 1.0)

    def forward(self, predictions, targets):
        # Seluruh rugi dihitung dalam float32 dan di luar autocast: Pearson, FFT, dan softmax
        # tidak boleh jatuh ke float16 (sesi 19: NaN, ISU-179).
        device_type = predictions.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            return self._forward_f32(predictions.float(), targets.float())

    def _forward_f32(self, predictions, targets):
        # --- Domain waktu: Negative Pearson, Persamaan 3.9 ---
        loss_time = (1.0 - self.pearson(predictions, targets)).mean()

        # --- Domain frekuensi ---
        if self.freq_loss == "mae_hr":
            # Persamaan 3.10-3.11; satuan bpm
            with torch.no_grad():
                hr_gt = self.soft_hr(targets)
            loss_freq = (self.soft_hr(predictions) - hr_gt).abs().mean() * FREQ_SATUAN[self.freq_satuan]
        else:
            # KL-Div mengharuskan input log_probabilities dan target probabilities
            logp = self._band_logpsd(predictions)
            logq = self._band_logpsd(targets)
            loss_freq = F.kl_div(logp, logq.exp(), reduction="batchmean")

        # Total, Persamaan 3.12
        total = loss_time + self.lambda_weight * loss_freq
        return total, loss_time, loss_freq
