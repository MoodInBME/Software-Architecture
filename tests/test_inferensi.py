"""Layanan inferensi uji pendahuluan: gerbang mutu, lencana sumber, dan kontrak usulan 2.2.0.

Semua uji memakai frame tiruan dan prediktor tiruan: tanpa kamera, model, atau jaringan.
"""

import json

import numpy as np
import pytest

from communication import topics
from communication.contracts import InferenceResult, UiCommand
from layanan._umum import PenerbitMemori
from layanan.inferensi import (
    LayananInferensi,
    SetelanInferensi,
    SumberWajahSimulasi,
    jendela_landmark,
    snr_pulsa_db,
)

FS = 30.0


def _prediksi(x):
    return np.tile([[0.4, -0.3]], (len(x), 1))


def _jalankan(lay, p, n_detik=21, wajah=lambda i: True, rgb=None):
    p.terbit(
        topics.TOPIC_UI_COMMAND,
        UiCommand(session_id="ui", command="start_session").to_json(),
        1,
    )
    src = SumberWajahSimulasi()
    for i in range(int(FS * n_detik)):
        t = i / FS
        lm, warna = src.frame(t)
        if rgb is not None:
            warna = rgb(i)
        r = lay.langkah(t, lm if wajah(i) else None, warna if wajah(i) else None)
        if r is not None:
            return r
    return None


def test_gerbang_lulus_mood_dan_hr():
    p = PenerbitMemori("s")
    r = _jalankan(LayananInferensi(p, _prediksi, SetelanInferensi(durasi_s=20)), p)
    d = json.loads(r.to_json())
    assert d["quality_passed"] is True and d["schema_version"] == "2.2.0"
    assert d["mood_label"] == "Rileks" and d["simulated"] is False
    assert abs(d["heart_rate_bpm"] - 72.0) < 3.0 and d["physio_used"] is True
    assert p.dari(topics.TOPIC_SIGNAL_QUALITY), (
        "kualitas sinyal tiap detik selama fase ukur"
    )
    assert p.dari(topics.TOPIC_INFERENCE_RESULT)[0]["mood_id"] == 3


def test_lencana_sumber_dari_flag_simulated():
    p = PenerbitMemori("s")
    r = _jalankan(
        LayananInferensi(p, _prediksi, SetelanInferensi(durasi_s=20), simulasi=True), p
    )
    assert json.loads(r.to_json())["simulated"] is True


def test_gerbang_gagal_wajah_kurang():
    p = PenerbitMemori("s")
    lay = LayananInferensi(p, _prediksi, SetelanInferensi(durasi_s=20, min_wajah=0.8))
    r = _jalankan(lay, p, wajah=lambda i: i % 2 == 0)  # wajah hanya di separuh frame
    d = json.loads(r.to_json())
    assert d["quality_passed"] is False and d["face_tracked_ratio"] == pytest.approx(
        0.5, abs=0.01
    )
    assert (
        d["heart_rate_bpm"] is None
        and d["physio_used"] is False
        and d["decision_margin"] == 0.0
    )


def test_gerbang_gagal_snr_rendah():
    rng = np.random.default_rng(0)
    p = PenerbitMemori("s")
    lay = LayananInferensi(p, _prediksi, SetelanInferensi(durasi_s=20, min_snr_db=-3.0))
    r = _jalankan(lay, p, rgb=lambda i: 120 + rng.normal(0, 2.0, 3))  # tanpa denyut
    d = json.loads(r.to_json())
    assert d["quality_passed"] is False and d["pulse_snr_db"] < -3.0


def test_end_session_membuang_sesi_tanpa_hasil():
    p = PenerbitMemori("s")
    lay = LayananInferensi(p, _prediksi, SetelanInferensi(durasi_s=5))
    p.terbit(
        topics.TOPIC_UI_COMMAND,
        UiCommand(session_id="ui", command="start_session").to_json(),
        1,
    )
    lay.langkah(0.0, None, None)
    p.terbit(
        topics.TOPIC_UI_COMMAND,
        UiCommand(session_id="ui", command="end_session").to_json(),
        1,
    )
    assert lay.langkah(10.0, None, None) is None and not lay.aktif
    assert p.dari(topics.TOPIC_INFERENCE_RESULT) == []


def test_snr_pulsa_dan_jendela():
    t = np.arange(0, 30, 1 / FS)
    bersih = np.sin(2 * np.pi * 1.2 * t)
    derau = np.random.default_rng(1).normal(0, 1, t.size)
    assert snr_pulsa_db(bersih, FS, 1.2) > 10 > snr_pulsa_db(derau, FS, 1.2)
    lm = np.zeros((200, 68, 2), np.float32)
    x = jendela_landmark(lm, 90, 15)
    assert x.shape == (8, 2, 90, 68)
    assert jendela_landmark(lm[:50], 90, 15).shape[0] == 0


def test_kontrak_2_1_0_tanpa_field_usulan_dan_aturan_gerbang():
    r = InferenceResult(
        session_id="s",
        mood_id=3,
        mood_label="Rileks",
        decision_margin=0.6,
        valence=0.4,
        arousal=-0.3,
    )
    d = json.loads(r.to_json())
    assert d["schema_version"] == "2.1.0" and "quality_passed" not in d
    with pytest.raises(ValueError, match="quality_passed"):
        InferenceResult(
            session_id="s",
            mood_id=4,
            mood_label="Netral",
            decision_margin=0.0,
            valence=0,
            arousal=0,
            heart_rate_bpm=70.0,
            quality_passed=False,
        ).to_json()
    with pytest.raises(ValueError, match="face_tracked_ratio"):
        InferenceResult(
            session_id="s",
            mood_id=4,
            mood_label="Netral",
            decision_margin=0.0,
            valence=0,
            arousal=0,
            face_tracked_ratio=1.5,
        ).to_json()
    # Penerima 2.1.0 membaca pesan 2.2.0 tanpa galat (field tak dikenal diabaikan).
    pesan = InferenceResult(
        session_id="s",
        mood_id=4,
        mood_label="Netral",
        decision_margin=0.0,
        valence=0,
        arousal=0,
        quality_passed=False,
    ).to_json()
    assert InferenceResult.from_json(pesan).quality_passed is False


def test_roi68_rerata_pipi():
    cv2 = pytest.importorskip("cv2")
    from data.preprocessing.roi68 import rerata_rgb_roi68

    bgr = np.zeros((480, 640, 3), np.uint8)
    bgr[:] = (10, 20, 30)  # B, G, R
    src = SumberWajahSimulasi()
    lm, _ = src.frame(0.0)
    assert np.allclose(rerata_rgb_roi68(bgr, lm), [30, 20, 10])
    assert np.isnan(rerata_rgb_roi68(bgr, None)).all()
    del cv2


def test_suara_bawaan_simulasi(monkeypatch):
    from layanan._umum import mode_dari_env
    from layanan.suara import ENV_MODE, MODE

    monkeypatch.delenv(ENV_MODE, raising=False)
    assert mode_dari_env(ENV_MODE, MODE, "simulasi", None) == "simulasi"


def test_prediktor_onnx_bertahap_tanpa_arena(monkeypatch):
    import onnxruntime as ort

    from layanan import inferensi

    dicatat = {"batch": [], "penyedia": None, "arena": None}

    class SesiPalsu:
        def __init__(self, path, opsi, providers):
            dicatat["penyedia"], dicatat["arena"] = providers, opsi.enable_cpu_mem_arena

        def run(self, _keluaran, masukan):
            x = masukan["masukan"]
            dicatat["batch"].append(len(x))
            return [np.zeros((len(x), 2), np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", SesiPalsu)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["AzureExecutionProvider", "CPUExecutionProvider"])
    f = inferensi.prediktor_onnx("model.onnx", potong=8)
    assert f(np.zeros((20, 2, 90, 68), np.float32)).shape == (20, 2)
    assert dicatat["batch"] == [8, 8, 4]
    assert dicatat["penyedia"] == ["CPUExecutionProvider"]
    assert dicatat["arena"] is False
    assert f(np.zeros((0, 2, 90, 68), np.float32)).shape == (0, 2)


def test_normalisasi_frame_kosong_tanpa_peringatan():
    import warnings

    from data.preprocessing.affect_windows import normalize_landmarks_seq

    seq = np.random.default_rng(0).uniform(0, 100, (3, 68, 2))
    seq[1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = normalize_landmarks_seq(seq)
    assert np.isnan(out[1]).all() and np.isfinite(out[[0, 2]]).all()


def test_ke_grid_dan_buang_window_gagal_lebih_10_persen():
    from layanan.inferensi import ke_grid

    # Kamera 30 fps dengan celah 0,5 detik di tengah: titik grid di celah menjadi NaN.
    t = np.concatenate([np.arange(0, 3, 1 / FS), np.arange(3.5, 6, 1 / FS)])
    seq = np.zeros((t.size, 68, 2), np.float32)
    g = ke_grid(t, seq, FS)
    assert g.shape[0] == int(np.floor(t[-1] * FS)) + 1
    gagal = np.isnan(g).any(axis=(1, 2))
    assert 13 <= gagal.sum() <= 16
    valid = ~gagal
    lm = np.nan_to_num(g)
    semua = jendela_landmark(lm, 90, 15)
    tersaring = jendela_landmark(lm, 90, 15, valid, 0.10)
    assert 0 < len(tersaring) < len(semua)


def test_bawaan_fase_ukur_120_detik():
    assert SetelanInferensi().durasi_s == 120.0 and SetelanInferensi().maks_gagal == 0.10
