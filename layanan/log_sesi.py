"""Log waktu sesi layanan inferensi, lapis pertama sinkronisasi (subbab 3.11.3 naskah).

Satu berkas JSONL per ``session_id`` di luar repo. Setiap baris memuat clock monotonik dan
jam sistem berdampingan, sehingga jam sistem yang berubah di tengah sesi tetap terlihat dan
selisihnya terhadap jam ECG PC-80B bisa dikoreksi luring. Isinya hanya nama peristiwa dan
angka agregat: tanpa frame, landmark, atau sinyal (ADR-14).
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from layanan._umum import log

ENV_LOG_SESI = "MOODIN_LOG_SESI"
FOLDER_BAWAAN = Path.home() / "moodin_runs" / "log_sesi"


def jarak_antar_frame(t: list[float]) -> dict:
    """Median dan p95 jarak antar-frame (ms) dari timestamp frame sesi."""
    d = np.diff(np.asarray(t, np.float64)) * 1000.0
    if d.size == 0:
        return {"jarak_frame_median_ms": None, "jarak_frame_p95_ms": None}
    return {
        "jarak_frame_median_ms": round(float(np.median(d)), 2),
        "jarak_frame_p95_ms": round(float(np.percentile(d, 95)), 2),
    }


class LogSesi:
    def __init__(self, folder=None, jam_mono=time.monotonic, jam_sistem=time.time):
        self.folder = Path(folder or os.environ.get(ENV_LOG_SESI) or FOLDER_BAWAAN)
        self.jam_mono, self.jam_sistem = jam_mono, jam_sistem

    def catat(self, session_id: str, peristiwa: str, **data) -> dict:
        mono, sistem = self.jam_mono(), self.jam_sistem()
        baris = {
            "session_id": session_id,
            "peristiwa": peristiwa,
            "t_monotonik_s": round(mono, 6),
            "t_sistem_epoch_s": round(sistem, 6),
            "t_sistem_lokal": datetime.fromtimestamp(sistem)
            .astimezone()
            .isoformat(timespec="milliseconds"),
            **data,
        }
        # session_id datang dari pesan MQTT, jadi dibersihkan sebelum jadi nama berkas.
        nama = re.sub(r"[^A-Za-z0-9_-]", "_", session_id)[:80] or "tanpa_id"
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(self.folder / f"{nama}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(baris, ensure_ascii=False) + "\n")
        except OSError as e:
            # Log yang gagal ditulis tidak boleh menghentikan fase ukur yang sedang berjalan.
            log("moodin-sw-log-sesi", f"gagal menulis log sesi: {e}")
        return baris
