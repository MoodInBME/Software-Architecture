"""Skema payload MQTT MoodIn (kontrak IPC 2.2.0) + validasi.

Memakai dataclass murni (tanpa dependensi eksternal). Setiap payload memuat field
wajib kontrak: ``schema_version``, ``session_id``, dan ``ts`` (epoch milidetik UTC,
integer). Semua field diisi lewat kata kunci.

Catatan selaras (lihat kontrak bagian 3.1 dan 3.2): ``Presence`` dan
``SignalQuality`` masih memakai isi versi mesin inferensi, belum isi kontrak.
"""

from __future__ import annotations

import json
import math
import secrets
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

from . import topics


def now_ms() -> int:
    """Waktu sekarang dalam epoch milidetik UTC (integer)."""
    return int(time.time() * 1000)


def new_session_id() -> str:
    """``<ISO8601-detik>_<4 hex acak>``, misalnya ``2026-11-22T13-40-00_a1b2``."""
    t = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S")
    return f"{t}_{secrets.token_hex(2)}"


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def _check_common(obj) -> None:
    if not isinstance(obj.session_id, str) or not obj.session_id:
        raise ValueError("session_id wajib berupa string tidak kosong")
    if isinstance(obj.ts, bool) or not isinstance(obj.ts, int) or obj.ts < 0:
        raise ValueError(f"ts harus integer epoch milidetik, dapat {obj.ts!r}")


# Field opsional 2.2.0 (ADR-18) di inference/result: tidak ditulis bila None. Sejak 14 Des 2026
# semua topik memakai satu versi (topics.CONTRACT_VERSION); VERSI_USULAN dipertahankan sebagai
# nama lama untuk skrip yang masih merujuknya.
VERSI_USULAN = topics.CONTRACT_VERSION
OPSIONAL_2_2_0 = (
    "quality_passed", "face_tracked_ratio", "pulse_snr_db",
    "stress_level", "stress_label", "stress_probability",
)
USULAN_2_2_0 = OPSIONAL_2_2_0
STRESS_LEVELS = (0, 1, 2)  # 0 Normal, 1 Stres Ringan, 2 Stres Akut (nama kelas menunggu KK-KELAS)


def _from_json(cls, payload):
    d = json.loads(payload)
    known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
    return cls(**known).validate()


@dataclass(kw_only=True)
class InferenceResult:
    """Payload moodin/inference/result. Mood dari jalur wajah saja."""

    session_id: str
    mood_id: int
    mood_label: str
    decision_margin: float
    valence: float
    arousal: float
    heart_rate_bpm: Optional[float] = None
    hrv_ms: Optional[float] = None
    physio_used: bool = False
    simulated: bool = False
    # Kontrak 2.2.0 (ADR-18): gerbang mutu sesi dan tingkat stres. Opsional, hanya ditulis bila diisi.
    quality_passed: Optional[bool] = None
    face_tracked_ratio: Optional[float] = None
    pulse_snr_db: Optional[float] = None
    stress_level: Optional[int] = None
    stress_label: Optional[str] = None
    stress_probability: Optional[float] = None
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        if self.face_tracked_ratio is not None and not 0.0 <= float(self.face_tracked_ratio) <= 1.0:
            raise ValueError(f"face_tracked_ratio harus di [0, 1], dapat {self.face_tracked_ratio}")
        if self.quality_passed is False and (self.physio_used or self.heart_rate_bpm is not None):
            # Sesi yang gagal gerbang mutu tidak boleh membawa angka yang bisa terbaca sebagai hasil.
            raise ValueError("quality_passed false tidak boleh disertai HR atau physio_used")
        if self.stress_level is not None and int(self.stress_level) not in STRESS_LEVELS:
            raise ValueError(f"stress_level harus salah satu dari {STRESS_LEVELS}, dapat {self.stress_level}")
        if self.stress_probability is not None and not 0.0 <= float(self.stress_probability) <= 1.0:
            raise ValueError(f"stress_probability harus di [0, 1], dapat {self.stress_probability}")
        if not (0 <= int(self.mood_id) <= 4):
            raise ValueError(f"mood_id di luar 0..4: {self.mood_id}")
        m = float(self.decision_margin)
        if not math.isfinite(m) or not (0.0 <= m <= 1.0):
            raise ValueError(f"decision_margin harus di [0, 1], dapat {m}")
        self.valence = _clamp(float(self.valence), -1.0, 1.0)
        self.arousal = _clamp(float(self.arousal), -1.0, 1.0)
        if self.heart_rate_bpm is not None and self.heart_rate_bpm <= 0:
            raise ValueError("heart_rate_bpm harus > 0 atau None")
        if self.hrv_ms is not None and self.hrv_ms < 0:
            raise ValueError("hrv_ms harus >= 0 atau None")
        return self

    def to_json(self):
        d = asdict(self.validate())
        for k in OPSIONAL_2_2_0:
            if d[k] is None:
                del d[k]
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


@dataclass(kw_only=True)
class GestureEvent:
    """Payload moodin/gesture/event. Tidak memuat landmark tangan."""

    session_id: str
    seq: int
    gesture: str
    x: Optional[float]
    y: Optional[float]
    score: float
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        if isinstance(self.seq, bool) or not isinstance(self.seq, int) or self.seq < 0:
            raise ValueError(f"seq harus integer >= 0, dapat {self.seq!r}")
        if self.gesture not in topics.GESTURES:
            raise ValueError(f"gesture tidak dikenal: {self.gesture!r}")
        tanpa_posisi = self.gesture in (topics.GESTURE_BACK, topics.GESTURE_HAND_LOST)
        if tanpa_posisi:
            if self.x is not None or self.y is not None:
                raise ValueError(f"x dan y harus null untuk {self.gesture}")
        else:
            for nama, v in (("x", self.x), ("y", self.y)):
                if v is None or not math.isfinite(float(v)) or not (0.0 <= v <= 1.0):
                    raise ValueError(
                        f"{nama} harus di [0, 1] untuk {self.gesture}, dapat {v!r}"
                    )
        if not math.isfinite(float(self.score)) or not (0.0 <= self.score <= 1.0):
            raise ValueError(f"score harus di [0, 1], dapat {self.score!r}")
        return self

    @property
    def qos(self) -> int:
        return topics.gesture_qos(self.gesture)

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


@dataclass(kw_only=True)
class SignalQuality:
    """Payload moodin/signal/quality (isi belum selaras kontrak bagian 3.2)."""

    session_id: str
    face_detected: bool
    snr_db: Optional[float] = None  # SNR sinyal rPPG
    illumination: Optional[float] = None  # 0..1 kecukupan cahaya
    roi_stability: Optional[float] = None  # 0..1 kestabilan ROI wajah
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        return self

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


@dataclass(kw_only=True)
class Presence:
    """Payload moodin/presence (retained + LWT; isi belum selaras kontrak bagian 3.1)."""

    session_id: str
    service: str
    status: str = topics.PRESENCE_ONLINE
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        return self

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


@dataclass(kw_only=True)
class UiCommand:
    """Payload moodin/ui/command, dari antarmuka ke mesin inferensi."""

    session_id: str
    command: str
    params: dict = field(default_factory=dict)
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        if not isinstance(self.command, str) or not self.command:
            raise ValueError("command wajib berupa string tidak kosong")
        return self

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


def _angka_atau_none(nama, v, lo=None, hi=None):
    if v is None:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{nama} harus angka atau null, dapat {v!r}")
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise ValueError(f"{nama} di luar [{lo}, {hi}]: {v}")


@dataclass(kw_only=True)
class VoiceRequest:
    """Payload moodin/voice/request, dari antarmuka ke layanan suara."""

    session_id: str
    action: str
    text: Optional[str] = None
    listen_s: float = 4.0
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        if self.action not in topics.VOICE_ACTIONS:
            raise ValueError(f"action harus salah satu dari {topics.VOICE_ACTIONS}, dapat {self.action!r}")
        if self.action == topics.VOICE_SAY and not (isinstance(self.text, str) and self.text.strip()):
            raise ValueError("action say butuh text yang tidak kosong")
        _angka_atau_none("listen_s", self.listen_s, 0.5, 10.0)
        return self

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


@dataclass(kw_only=True)
class VoiceEvent:
    """Payload moodin/voice/event. Hanya niat; audio dan teks ucapan tidak dikirim."""

    session_id: str
    intent: str
    score: float
    source: str
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        if self.intent not in topics.VOICE_INTENTS:
            raise ValueError(f"intent tidak dikenal: {self.intent!r}")
        _angka_atau_none("score", self.score, 0.0, 1.0)
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("source wajib diisi, mis. google atau simulasi")
        return self

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)


@dataclass(kw_only=True)
class WeatherCurrent:
    """Payload moodin/weather/current (retained)."""

    session_id: str
    temperature_c: Optional[float]
    humidity_pct: Optional[float]
    weather_code: Optional[int]
    condition: str
    observed_at: int
    source: str
    stale: bool = False
    schema_version: str = topics.CONTRACT_VERSION
    ts: int = field(default_factory=now_ms)

    def validate(self):
        _check_common(self)
        _angka_atau_none("temperature_c", self.temperature_c, -60.0, 70.0)
        _angka_atau_none("humidity_pct", self.humidity_pct, 0.0, 100.0)
        if self.weather_code is not None and (
            isinstance(self.weather_code, bool) or not isinstance(self.weather_code, int)
        ):
            raise ValueError(f"weather_code harus integer atau null, dapat {self.weather_code!r}")
        if isinstance(self.observed_at, bool) or not isinstance(self.observed_at, int):
            raise ValueError("observed_at harus integer epoch milidetik")
        if not isinstance(self.condition, str) or not self.condition:
            raise ValueError("condition wajib diisi")
        return self

    def to_json(self):
        return json.dumps(asdict(self.validate()), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload):
        return _from_json(cls, payload)
