"""Layanan suara: perintah suara singkat dan pembacaan teks, lewat moodin/voice/*.

Mode (``--mode`` atau variabel ``MOODIN_SUARA``; bawaan ``simulasi``):
  * ``mati``      layanan tidak berjalan; tidak ada mikrofon dan tidak ada permintaan jaringan.
  * ``simulasi``  tanpa mikrofon dan tanpa Google: ``listen`` memakai kalimat dari daftar
                  skrip, ``say`` hanya dicatat panjangnya.
  * ``google``    Google Cloud Speech-to-Text dan Text-to-Speech. Kredensial akun layanan
                  dibaca pustaka Google dari ``GOOGLE_APPLICATION_CREDENTIALS``; berkasnya
                  disimpan di luar repo dan tidak pernah dibaca atau dicetak oleh modul ini.

Alur: antarmuka menerbitkan ``moodin/voice/request`` ``{"action": "listen"}`` saat pengguna
memilih tombol mikrofon. Layanan merekam paling lama ``listen_s`` detik ke memori, mengirim ke
STT, mencocokkan teks ke salah satu niat, lalu menerbitkan ``moodin/voice/event`` berisi niat
saja. Audio dan teks ucapan dibuang setelah dicocokkan dan tidak pernah ditulis ke disk atau
dikirim lewat MQTT. ``{"action": "say", "text": ...}`` dibacakan lewat TTS; audionya juga
hanya ada di memori.

Dialog dua arah sederhana (bawaan nyala, matikan dengan ``--tanpa-dialog``): layanan juga mendengarkan
``moodin/ui/command`` dan ``moodin/inference/result`` lalu berbicara sendiri:

  * ``wake`` (pengguna membangunkan cermin dari standby): sapaan dan ajakan mulai mengukur;
  * ``start_session``: pemberitahuan bahwa pengukuran 120 detik dimulai, tetap diam;
  * hasil inferensi: ringkasan dibacakan (suasana hati, tingkat stres bila ada), atau
    permintaan mengulang bila gerbang mutu gagal; hasil simulasi disebut simulasi.

Kalimat dibuat dari angka agregat di payload; tidak ada audio atau teks yang disimpan.

    python -m layanan.suara --mode simulasi --tanpa-broker --uji-dengar 3
    python -m layanan.suara --mode google
"""

from __future__ import annotations

import argparse
import os
import re
import threading
import time
from itertools import cycle

from communication import topics
from communication.contracts import VoiceEvent, VoiceRequest
from layanan._umum import (
    Penerbit,
    buat_penerbit,
    log,
    mode_dari_env,
    tambah_argumen_broker,
)

NAMA = "moodin-sw-suara"
ENV_MODE = "MOODIN_SUARA"
ENV_KREDENSIAL = "GOOGLE_APPLICATION_CREDENTIALS"
MODE = ("mati", "simulasi", "google")
BAHASA = "id-ID"
FS_REKAM = 16000

# Kata kunci per niat; kalimat cocok bila memuat salah satu frasa sebagai kata utuh.
FRASA = {
    "mulai_sesi": ("mulai", "ukur", "periksa", "cek mood", "mulai sesi"),
    "lihat_hasil": ("hasil", "lihat hasil", "tunjukkan hasil"),
    "kembali": ("kembali", "batal", "tutup", "beranda"),
    "cuaca": ("cuaca", "hujan", "suhu"),
    "latihan_napas": ("napas", "nafas", "bernapas", "relaksasi", "tenang"),
}

SKRIP_SIMULASI = (
    "mulai sesi",
    "lihat hasil",
    "cuaca hari ini",
    "ayo latihan napas",
    "kembali",
    "apa kabar",
)


def cocokkan_niat(teks: str) -> tuple[str, float]:
    """(niat, skor). Skor 1 bila tepat satu niat cocok, 0,5 bila lebih dari satu (diambil yang pertama)."""
    t = " " + re.sub(r"[^a-z0-9 ]+", " ", teks.lower()) + " "
    cocok = [n for n, fs in FRASA.items() if any(f" {f} " in t for f in fs)]
    if not cocok:
        return "tidak_dikenal", 0.0
    return cocok[0], 1.0 if len(cocok) == 1 else 0.5


class PengenalSimulasi:
    def __init__(self):
        self._skrip = cycle(SKRIP_SIMULASI)

    def kenali(self, audio: bytes | None) -> str:
        return next(self._skrip)


class PenyuaraSimulasi:
    def __init__(self):
        self.diucapkan: list[int] = []

    def ucapkan(self, teks: str) -> None:
        self.diucapkan.append(len(teks))


class MikrofonSimulasi:
    def rekam(self, detik: float) -> bytes | None:
        return None


class MikrofonSounddevice:
    """PCM16 mono 16 kHz ke memori. Tidak ada berkas sementara."""

    def __init__(self):
        try:
            import sounddevice as sd
        except ImportError as e:
            raise SystemExit(
                "Mode google butuh paket sounddevice untuk mikrofon: pip install sounddevice"
            ) from e
        self.sd = sd

    def rekam(self, detik: float) -> bytes:
        rek = self.sd.rec(
            int(detik * FS_REKAM), samplerate=FS_REKAM, channels=1, dtype="int16"
        )
        self.sd.wait()
        b = rek.tobytes()
        del rek
        return b


def _cek_kredensial() -> None:
    path = os.environ.get(ENV_KREDENSIAL)
    if not path or not os.path.isfile(path):
        raise SystemExit(
            f"Mode google butuh {ENV_KREDENSIAL} berisi jalur berkas akun layanan di luar repo. "
            "Variabel itu kosong atau berkasnya tidak ada."
        )


class PengenalGoogle:
    def __init__(self):
        _cek_kredensial()
        try:
            from google.cloud import speech
        except ImportError as e:
            raise SystemExit("Pasang google-cloud-speech untuk mode google.") from e
        self.speech = speech
        self.klien = speech.SpeechClient()
        self.konfig = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=FS_REKAM,
            language_code=BAHASA,
        )

    def kenali(self, audio: bytes) -> str:
        r = self.klien.recognize(
            config=self.konfig, audio=self.speech.RecognitionAudio(content=audio)
        )
        return " ".join(
            h.alternatives[0].transcript for h in r.results if h.alternatives
        )


class PenyuaraGoogle:
    def __init__(self):
        _cek_kredensial()
        try:
            from google.cloud import texttospeech as tts
            import sounddevice as sd
        except ImportError as e:
            raise SystemExit(
                "Pasang google-cloud-texttospeech dan sounddevice untuk mode google."
            ) from e
        import numpy as np

        self.tts, self.sd, self.np = tts, sd, np
        self.klien = tts.TextToSpeechClient()
        self.suara = tts.VoiceSelectionParams(language_code=BAHASA)
        self.audio = tts.AudioConfig(
            audio_encoding=tts.AudioEncoding.LINEAR16, sample_rate_hertz=FS_REKAM
        )

    def ucapkan(self, teks: str) -> None:
        r = self.klien.synthesize_speech(
            input=self.tts.SynthesisInput(text=teks),
            voice=self.suara,
            audio_config=self.audio,
        )
        # LINEAR16 dari TTS diawali header WAV 44 bait.
        pcm = self.np.frombuffer(r.audio_content[44:], dtype=self.np.int16)
        self.sd.play(pcm, FS_REKAM)
        self.sd.wait()
        del pcm, r


class LayananSuara:
    def __init__(self, penerbit: Penerbit, mikrofon, pengenal, penyuara, sumber: str):
        self.p, self.mik, self.pengenal, self.penyuara, self.sumber = (
            penerbit,
            mikrofon,
            pengenal,
            penyuara,
            sumber,
        )
        # Rekam dan STT memakan detik; dijalankan di utas sendiri agar loop jaringan MQTT
        # tidak tertahan, dan satu per satu agar mikrofon tidak dibuka dua kali.
        self._sibuk = threading.Lock()
        penerbit.langgan(topics.TOPIC_VOICE_REQUEST, topics.QOS_VOICE, self._permintaan)

    def _permintaan(self, payload: str) -> None:
        try:
            req = VoiceRequest.from_json(payload)
        except (ValueError, TypeError, KeyError) as e:
            log(NAMA, f"voice/request diabaikan, payload tidak sah: {e}")
            return
        tugas = (
            (lambda: self.penyuara.ucapkan(req.text))
            if req.action == topics.VOICE_SAY
            else (lambda: self.dengar(req.listen_s))
        )
        threading.Thread(
            target=self._jalankan, args=(tugas, req.action), daemon=True
        ).start()

    def _jalankan(self, tugas, aksi: str) -> None:
        if not self._sibuk.acquire(blocking=False):
            log(NAMA, f"{aksi} diabaikan: permintaan sebelumnya belum selesai")
            return
        try:
            tugas()
        finally:
            self._sibuk.release()

    def dengar(self, detik: float) -> VoiceEvent:
        audio = self.mik.rekam(detik)
        teks = self.pengenal.kenali(audio)
        del audio
        niat, skor = cocokkan_niat(teks)
        del teks
        ev = VoiceEvent(
            session_id=self.p.session_id, intent=niat, score=skor, source=self.sumber
        ).validate()
        self.p.terbit(topics.TOPIC_VOICE_EVENT, ev.to_json(), topics.QOS_VOICE)
        return ev


KALIMAT_SAPAAN = "Halo. Ingin mengukur stres dan suasana hati sekarang? Pilih Mulai atau ucapkan mulai."
KALIMAT_MULAI = "Pengukuran dimulai. Tetap diam dan jangan bicara selama dua menit."


def kalimat_hasil(d: dict) -> str:
    """Ringkasan hasil inferensi untuk dibacakan. Tidak menyebut angka peluang sebagai persen
    pasti; hasil simulasi selalu disebut simulasi."""
    awal = "Ini hasil simulasi. " if d.get("simulated") else ""
    if d.get("quality_passed") is False:
        return awal + "Data belum cukup. Hadap ke cermin, jangan bergerak, lalu ulangi."
    bagian = [f"Suasana hati {d.get('mood_label', 'tidak diketahui').lower()}."]
    if d.get("stress_label"):
        bagian.append(f"Tingkat stres {str(d['stress_label']).lower()}.")
    if d.get("heart_rate_bpm") is not None:
        bagian.append(f"Detak jantung sekitar {round(float(d['heart_rate_bpm']))} per menit.")
    bagian.append("Hasil ini bukan diagnosis medis.")
    return awal + " ".join(bagian)


class Dialog:
    """Sapaan, pemberitahuan mulai ukur, dan pembacaan hasil lewat penyuara layanan."""

    def __init__(self, penerbit: Penerbit, layanan: LayananSuara):
        self.lay = layanan
        self.diucapkan: list[str] = []
        penerbit.langgan(topics.TOPIC_UI_COMMAND, topics.QOS_UI_COMMAND, self._perintah)
        penerbit.langgan(
            topics.TOPIC_INFERENCE_RESULT, topics.QOS_INFERENCE_RESULT, self._hasil
        )

    def _ucap(self, teks: str) -> None:
        self.diucapkan.append(teks)
        threading.Thread(
            target=self.lay._jalankan,
            args=(lambda: self.lay.penyuara.ucapkan(teks), "say"),
            daemon=True,
        ).start()

    def _perintah(self, payload: str) -> None:
        import json

        try:
            perintah = json.loads(payload).get("command")
        except (ValueError, AttributeError):
            return
        if perintah == "wake":
            self._ucap(KALIMAT_SAPAAN)
        elif perintah == "start_session":
            self._ucap(KALIMAT_MULAI)

    def _hasil(self, payload: str) -> None:
        import json

        try:
            d = json.loads(payload)
        except ValueError:
            return
        if isinstance(d, dict):
            self._ucap(kalimat_hasil(d))


def buat_layanan(p: Penerbit, mode: str) -> LayananSuara:
    if mode == "google":
        _cek_kredensial()
        return LayananSuara(
            p, MikrofonSounddevice(), PengenalGoogle(), PenyuaraGoogle(), "google"
        )
    return LayananSuara(
        p,
        MikrofonSimulasi(),
        PengenalSimulasi(),
        PenyuaraSimulasi(),
        topics.SOURCE_SIMULATION,
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=MODE, help=f"bawaan dari {ENV_MODE}, atau simulasi")
    ap.add_argument(
        "--uji-dengar",
        type=int,
        default=0,
        metavar="N",
        help="jalankan N kali dengar lalu keluar (uji tanpa UI)",
    )
    ap.add_argument(
        "--detik", type=float, default=0.0, help="berhenti setelah N detik (0 = terus)"
    )
    ap.add_argument(
        "--tanpa-dialog",
        action="store_true",
        help="jangan menyapa, mengumumkan mulai ukur, atau membacakan hasil",
    )
    tambah_argumen_broker(ap)
    args = ap.parse_args()
    # Bawaan simulasi (sesi 16): google hanya bila diminta dan kredensial ada (periksa di atas).
    mode = mode_dari_env(ENV_MODE, MODE, "simulasi", args.mode)
    if mode == "mati":
        log(NAMA, f"mode mati; set {ENV_MODE}=simulasi atau google untuk menyalakan.")
        return
    p = buat_penerbit(args, NAMA)
    lay = buat_layanan(p, mode)
    if not args.tanpa_dialog:
        Dialog(p, lay)
    try:
        if args.uji_dengar:
            for _ in range(args.uji_dengar):
                lay.dengar(1.0)
            return
        mulai = time.monotonic()
        while args.detik <= 0 or time.monotonic() - mulai < args.detik:
            time.sleep(0.2)
    except KeyboardInterrupt:
        log(NAMA, "dihentikan")
    finally:
        p.tutup()


if __name__ == "__main__":
    main()
