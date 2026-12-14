"""Sesi 20: rotasi landmark (ISU-184), ROI gestur (ISU-182), SNR berjalan, kontrak 2.2.0 (ISU-181)."""

import argparse
import json
import math

import numpy as np
import pytest

from communication import topics
from communication.contracts import InferenceResult
from data.preprocessing import affect_windows as W
from data.preprocessing.landmark_extraction_mediapipe import normalize_landmarks
from interaction import tangan_sintetis as ts
from interaction.gesture_state import (
    MesinGestur,
    SetelanGestur,
    kalibrasi_area,
    muat_area,
    simpan_area,
)
from layanan.gestur import setelan_dari_args
from layanan.inferensi import snr_berjalan


def _wajah(rng):
    pts = rng.normal(size=(68, 2)).astype(np.float32)
    pts[36], pts[45] = (-1.0, 0.0), (1.0, 0.0)
    return pts


def _putar(pts, sudut):
    c, s = math.cos(sudut), math.sin(sudut)
    return pts @ np.array([[c, s], [-s, c]], np.float32)


# ------------------------------------------------------------------ rotasi landmark
def test_rotasi_bawaan_mati_dan_sama_dengan_versi_lama():
    assert W.ROTASI_LANDMARK is False
    pts = _putar(_wajah(np.random.default_rng(0)), 0.3)[None]
    lama = pts - pts.mean(axis=1, keepdims=True)
    lama /= np.linalg.norm(lama[:, 36] - lama[:, 45], axis=-1)[:, None, None] + 1e-6
    np.testing.assert_allclose(W.normalize_landmarks_seq(pts), lama, atol=1e-6)


def test_rotasi_membuat_mata_horizontal_dan_invarian_roll():
    wajah = _wajah(np.random.default_rng(1))
    acuan = W.normalize_landmarks_seq(wajah[None], rotasi=True)
    for sudut in (-0.6, -0.1, 0.25, 0.9):
        x = W.normalize_landmarks_seq(_putar(wajah, sudut)[None] + 5.0, rotasi=True)
        assert abs(float(W.sudut_roll(x)[0])) < 1e-5
        assert x[0, 45, 0] > x[0, 36, 0]
        np.testing.assert_allclose(x, acuan, atol=1e-5)


def test_rotasi_frame_nan_tetap_nan():
    seq = np.stack(
        [_wajah(np.random.default_rng(2)), np.full((68, 2), np.nan, np.float32)]
    )
    out = W.normalize_landmarks_seq(seq, rotasi=True)
    assert np.isfinite(out[0]).all() and np.isnan(out[1]).all()


def test_normalize_landmarks_satu_frame_satu_jalur():
    pts = _putar(_wajah(np.random.default_rng(3)), 0.4)
    np.testing.assert_allclose(
        normalize_landmarks(pts), W.normalize_landmarks_seq(pts[None])[0]
    )
    np.testing.assert_allclose(
        normalize_landmarks(pts, rotasi=True),
        W.normalize_landmarks_seq(pts[None], rotasi=True)[0],
    )


# ------------------------------------------------------------------ ROI gestur
def _tunjuk_di(x_frame, y_frame):
    """Tangan menunjuk dengan pangkal telunjuk di (x_frame, y_frame) koordinat kamera."""
    lm = ts.tunjuk()
    geser = np.array([x_frame, y_frame]) - lm[5]
    return lm + geser


def test_tangan_di_luar_roi_tidak_menghasilkan_pointer_di_tepi():
    s = SetelanGestur(
        area_x=(0.3, 0.7), area_y=(0.3, 0.7), tepi_abai=0.05, cermin=False
    )
    m = MesinGestur(s)
    assert m.langkah(_tunjuk_di(0.95, 0.5), 0.9, 0.0) == []  # 0,25 di luar ROI
    out = m.langkah(_tunjuk_di(0.72, 0.5), 0.9, 0.1)  # di dalam tepi_abai: clamp ke 1
    ptr = [p for p in out if p.gesture == topics.GESTURE_POINTER]
    assert ptr and ptr[0].x == pytest.approx(1.0)


def test_kalibrasi_area_persentil_dan_lebar_minimum():
    rng = np.random.default_rng(4)
    titik = np.column_stack([rng.uniform(0.4, 0.8, 500), rng.uniform(0.1, 0.5, 500)])
    ax, ay = kalibrasi_area(titik, pad=0.0)
    assert ax[0] == pytest.approx(0.42, abs=0.02) and ax[1] == pytest.approx(
        0.78, abs=0.02
    )
    assert ay[0] == pytest.approx(0.12, abs=0.02) and ay[1] == pytest.approx(
        0.48, abs=0.02
    )
    sempit = np.column_stack([np.full(100, 0.99), np.full(100, 0.5)])
    bx, by = kalibrasi_area(sempit)
    assert bx == (0.8, 1.0) and by[1] - by[0] == pytest.approx(0.2)
    with pytest.raises(ValueError, match="minimal"):
        kalibrasi_area(titik[:5])


def test_simpan_muat_area_dan_setelan_dari_args(tmp_path):
    berkas = tmp_path / "area.json"
    simpan_area(str(berkas), (0.1, 0.6), (0.2, 0.9), {"n_titik": 77})
    d = json.loads(berkas.read_text())
    assert d == {"area_x": [0.1, 0.6], "area_y": [0.2, 0.9], "n_titik": 77}
    assert muat_area(str(berkas)) == ((0.1, 0.6), (0.2, 0.9))
    s = setelan_dari_args(argparse.Namespace(area="", berkas_area=str(berkas)))
    assert s.area_x == (0.1, 0.6)
    s2 = setelan_dari_args(
        argparse.Namespace(area="0.2,0.8,0.1,0.7", berkas_area=str(berkas))
    )
    assert s2.area_y == (0.1, 0.7)
    s3 = setelan_dari_args(
        argparse.Namespace(area="", berkas_area=str(tmp_path / "tidak_ada.json"))
    )
    assert s3.area_x == SetelanGestur().area_x
    with pytest.raises(SystemExit):
        setelan_dari_args(argparse.Namespace(area="0.2,0.8", berkas_area=""))


# ------------------------------------------------------------------ SNR berjalan
def test_snr_berjalan_butuh_10_detik_dan_memakai_waktu():
    fs, hr = 30.0, 72.0
    t = np.arange(0, 20, 1 / fs)
    pulsa = 0.01 * np.sin(2 * np.pi * hr / 60 * t)
    rgb = np.column_stack([100 + 0.3 * pulsa, 120 + pulsa, 90 + 0.2 * pulsa])
    assert snr_berjalan(list(t[: int(5 * fs)]), list(rgb[: int(5 * fs)]), fs) is None
    snr = snr_berjalan(list(t), list(rgb), fs)
    assert snr is not None and snr > 0


# ------------------------------------------------------------------ kontrak 2.2.0
def test_kontrak_satu_versi_dan_field_stres_opsional():
    r = InferenceResult(
        session_id="s",
        mood_id=0,
        mood_label="Ceria",
        decision_margin=0.5,
        valence=0.2,
        arousal=0.3,
        stress_level=2,
        stress_label="Stres Akut",
        stress_probability=0.81,
    )
    d = json.loads(r.to_json())
    assert d["schema_version"] == topics.CONTRACT_VERSION == "2.2.0"
    assert d["stress_level"] == 2 and "quality_passed" not in d
    kosong = json.loads(
        InferenceResult(
            session_id="s",
            mood_id=4,
            mood_label="Netral",
            decision_margin=0.0,
            valence=0,
            arousal=0,
        ).to_json()
    )
    assert "stress_level" not in kosong and kosong["schema_version"] == "2.2.0"
    with pytest.raises(ValueError, match="stress_level"):
        InferenceResult(
            session_id="s",
            mood_id=4,
            mood_label="Netral",
            decision_margin=0.0,
            valence=0,
            arousal=0,
            stress_level=3,
        ).to_json()
    with pytest.raises(ValueError, match="stress_probability"):
        InferenceResult(
            session_id="s",
            mood_id=4,
            mood_label="Netral",
            decision_margin=0.0,
            valence=0,
            arousal=0,
            stress_probability=1.2,
        ).to_json()
