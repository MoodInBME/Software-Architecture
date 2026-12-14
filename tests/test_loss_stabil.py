"""Stabilitas numerik STCHybridLoss (sesi 20, ISU-179)."""

import math

import pytest
import torch

from models.stc_rppg.loss import FREQ_SATUAN, STCHybridLoss

FPS = 30.0


def _sinus(bpm, n=128, fase=0.0):
    t = torch.arange(n, dtype=torch.float32) / FPS
    return torch.sin(2 * math.pi * bpm / 60.0 * t + fase)[None]


def test_satuan_hz_sama_dengan_bpm_dibagi_60():
    pred, gt = _sinus(72), _sinus(90)
    _, lt_bpm, lf_bpm = STCHybridLoss(fps=FPS, freq_satuan="bpm")(pred, gt)
    _, lt_hz, lf_hz = STCHybridLoss(fps=FPS, freq_satuan="hz")(pred, gt)
    assert lf_hz.item() == pytest.approx(lf_bpm.item() / 60.0, rel=1e-5)
    assert lt_hz.item() == pytest.approx(lt_bpm.item())
    assert FREQ_SATUAN["hz"] == pytest.approx(1 / 60)


def test_satuan_tidak_dikenal_ditolak():
    with pytest.raises(ValueError):
        STCHybridLoss(freq_satuan="rad")


def test_bawaan_tetap_bpm():
    assert STCHybridLoss().freq_satuan == "bpm"


def test_prediksi_datar_tidak_nan():
    crit = STCHybridLoss(fps=FPS)
    total, lt, lf = crit(torch.zeros(1, 128), _sinus(80))
    assert torch.isfinite(total) and torch.isfinite(lt) and torch.isfinite(lf)
    assert lt.item() == pytest.approx(1.0, abs=1e-4)  # korelasi 0, bukan NaN


def test_pearson_terbatas_dan_identik_satu():
    r = STCHybridLoss.pearson(_sinus(75), _sinus(75))
    assert r.item() == pytest.approx(1.0, abs=1e-5)
    besar = _sinus(75) * 1e30
    assert torch.isfinite(STCHybridLoss.pearson(besar, _sinus(75))).all()


def test_rugi_float32_di_dalam_autocast_bfloat16():
    crit = STCHybridLoss(fps=FPS, freq_satuan="hz")
    pred = _sinus(70).to(torch.bfloat16).requires_grad_(True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        total, lt, lf = crit(pred, _sinus(70, fase=0.3))
    assert (
        total.dtype == torch.float32
        and lt.dtype == torch.float32
        and lf.dtype == torch.float32
    )
    total.backward()
    assert torch.isfinite(pred.grad).all()
