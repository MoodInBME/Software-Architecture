"""Layanan cuaca: tomorrow.io (Realtime API v4) -> moodin/weather/current (retained).

Mode (``--mode`` atau variabel ``MOODIN_CUACA``; bawaan ``mati``):
  * ``mati``      tidak ada permintaan jaringan; pesan cuaca retained di broker dihapus, lalu
                  layanan berhenti.
  * ``simulasi``  nilai sintetis yang berubah pelan, ``source`` = ``simulasi``.
  * ``tomorrow``  permintaan ke api.tomorrow.io (data nyata, ``source`` = ``tomorrow.io``).
                  Kunci dari ``TOMORROW_API_KEY``; lokasi dari ``--lokasi`` atau ``MOODIN_LOKASI``
                  (``lintang,bujur``).
  * ``otomatis``  ``tomorrow`` bila ``TOMORROW_API_KEY`` ada, selain itu ``simulasi``. Mode
                  terpilih dicetak, kunci tidak.

Sumber selalu jujur: ``source`` = ``simulasi`` hanya dari KlienSimulasi, ``tomorrow.io`` hanya
dari respons tomorrow.io. Cache berkas dari sumber lain (misalnya sisa mode simulasi) tidak
dipakai, dan saat mulai pesan retained lama dihapus dulu. Tanpa itu, pesan cuaca simulasi yang
di-retain broker tetap terkirim ke UI setelah layanan pindah ke mode nyata atau mati, dan UI
menandai seluruh layar sebagai simulasi (log Jetson 7 Des, J8).

Permintaan dibatasi oleh ``--interval-s`` (bawaan 900 s, jauh di bawah batas paket gratis).
Hasil terakhir disimpan di memori dan, bila ``--cache`` diberi, di berkas JSON di luar repo
(hanya data cuaca, tanpa kunci). Bila permintaan gagal, data terakhir diterbitkan ulang dengan
``stale`` = true agar UI bisa menandainya. Kunci API tidak pernah dicetak; pesan galat
menyamarkannya.

    python -m layanan.cuaca --mode simulasi --tanpa-broker --detik 3 --interval-s 1
    python -m layanan.cuaca --mode otomatis --lokasi=-7.2819,112.7949
    python -m layanan.cuaca --mode tomorrow --lokasi=-7.2819,112.7949 --cache D:/moodin_runs/cuaca.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from communication import topics
from communication.contracts import WeatherCurrent, now_ms
from layanan._umum import (
    Penerbit,
    buat_penerbit,
    log,
    mode_dari_env,
    tambah_argumen_broker,
)

NAMA = "moodin-sw-cuaca"
ENV_MODE = "MOODIN_CUACA"
ENV_KUNCI = "TOMORROW_API_KEY"
ENV_LOKASI = "MOODIN_LOKASI"
MODE = ("mati", "simulasi", "tomorrow", "otomatis")
SUMBER_NYATA = "tomorrow.io"
URL = "https://api.tomorrow.io/v4/weather/realtime"

# Kode cuaca tomorrow.io ke label singkat Indonesia untuk layar cermin.
KONDISI = {
    1000: "Cerah",
    1100: "Cerah berawan",
    1101: "Berawan sebagian",
    1102: "Berawan",
    1001: "Mendung",
    2000: "Berkabut",
    2100: "Kabut tipis",
    4000: "Gerimis",
    4001: "Hujan",
    4200: "Hujan ringan",
    4201: "Hujan lebat",
    8000: "Badai petir",
}


def kondisi(kode: int | None) -> str:
    return (
        KONDISI.get(kode, "Tidak diketahui") if kode is not None else "Tidak diketahui"
    )


def urai_lokasi(teks: str | None) -> tuple[float, float]:
    if not teks:
        raise SystemExit(
            f"Lokasi kosong. Isi --lokasi atau {ENV_LOKASI} dengan lintang,bujur."
        )
    try:
        lat, lon = (float(v) for v in teks.split(","))
    except ValueError:
        raise SystemExit(
            f"Lokasi {teks!r} tidak sah. Tulis lintang,bujur, mis. -7.2819,112.7949."
        ) from None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise SystemExit(f"Lokasi {teks!r} di luar rentang lintang dan bujur.")
    return lat, lon


def samarkan(teks: str, kunci: str) -> str:
    return teks.replace(kunci, "***") if kunci else teks


def urai_respons(d: dict) -> dict:
    """Respons Realtime v4 -> isi WeatherCurrent tanpa session_id."""
    try:
        nilai = d["data"]["values"]
        waktu = d["data"]["time"]
    except (KeyError, TypeError) as e:
        raise ValueError(
            f"Respons tomorrow.io tanpa data.values atau data.time: {e}"
        ) from e
    from datetime import datetime

    observed = int(
        datetime.fromisoformat(waktu.replace("Z", "+00:00")).timestamp() * 1000
    )
    kode = nilai.get("weatherCode")
    kode = int(kode) if kode is not None else None
    suhu = nilai.get("temperature")
    lembap = nilai.get("humidity")
    return {
        "temperature_c": None if suhu is None else round(float(suhu), 1),
        "humidity_pct": None if lembap is None else round(float(lembap), 0),
        "weather_code": kode,
        "condition": kondisi(kode),
        "observed_at": observed,
        "source": SUMBER_NYATA,
    }


class KlienTomorrow:
    sumber = SUMBER_NYATA

    def __init__(self, kunci: str, lat: float, lon: float, batas_waktu_s: float = 10.0):
        if not kunci:
            raise SystemExit(
                f"Kunci API kosong. Isi variabel lingkungan {ENV_KUNCI}; jangan tulis kunci ke berkas."
            )
        self.kunci, self.lat, self.lon, self.batas = kunci, lat, lon, batas_waktu_s

    def ambil(self) -> dict:
        q = urllib.parse.urlencode(
            {
                "location": f"{self.lat},{self.lon}",
                "units": "metric",
                "apikey": self.kunci,
            }
        )
        req = urllib.request.Request(
            f"{URL}?{q}", headers={"accept": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=self.batas) as r:
                return urai_respons(json.loads(r.read().decode("utf-8")))
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"tomorrow.io menjawab HTTP {e.code}; periksa kunci dan kuota."
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RuntimeError(
                samarkan(f"tomorrow.io tidak terjangkau: {e}", self.kunci)
            ) from None


class KlienSimulasi:
    sumber = topics.SOURCE_SIMULATION

    def __init__(self):
        self.t0 = time.time()

    def ambil(self) -> dict:
        f = (time.time() - self.t0) / 60.0
        kode = (1000, 1101, 1001, 4200)[int(f) % 4]
        return {
            "temperature_c": round(29.0 + 2.0 * math.sin(f), 1),
            "humidity_pct": float(round(70 + 10 * math.cos(f))),
            "weather_code": kode,
            "condition": kondisi(kode),
            "observed_at": now_ms(),
            "source": topics.SOURCE_SIMULATION,
        }


class Cache:
    """Data cuaca terakhir di memori dan opsional di berkas. Tidak menyimpan kunci."""

    def __init__(self, berkas: str | None = None, sumber: str | None = None):
        self.berkas = Path(berkas) if berkas else None
        self.isi: dict | None = None
        self.diambil_ms: int | None = None
        if self.berkas and self.berkas.exists():
            try:
                d = json.loads(self.berkas.read_text(encoding="utf-8"))
                isi, diambil = d["isi"], int(d["diambil_ms"])
                if sumber is not None and isi.get("source") != sumber:
                    log(NAMA, f"cache {self.berkas} dari sumber {isi.get('source')!r}, diabaikan")
                else:
                    self.isi, self.diambil_ms = isi, diambil
            except (ValueError, KeyError, TypeError, AttributeError) as e:
                log(NAMA, f"cache {self.berkas} tidak terbaca, diabaikan: {e}")

    def simpan(self, isi: dict) -> None:
        self.isi, self.diambil_ms = isi, now_ms()
        if self.berkas:
            self.berkas.parent.mkdir(parents=True, exist_ok=True)
            self.berkas.write_text(
                json.dumps({"isi": isi, "diambil_ms": self.diambil_ms}),
                encoding="utf-8",
            )

    def segar(self, interval_s: float) -> bool:
        return (
            self.diambil_ms is not None
            and now_ms() - self.diambil_ms < interval_s * 1000
        )


class LayananCuaca:
    def __init__(self, penerbit: Penerbit, klien, cache: Cache, interval_s: float):
        self.p, self.klien, self.cache, self.interval_s = (
            penerbit,
            klien,
            cache,
            interval_s,
        )

    def siklus(self) -> WeatherCurrent | None:
        """Ambil bila cache sudah lewat interval, lalu terbitkan. None bila belum ada data sama sekali."""
        basi = False
        if not self.cache.segar(self.interval_s):
            try:
                self.cache.simpan(self.klien.ambil())
            except (RuntimeError, ValueError) as e:
                log(NAMA, str(e))
                basi = True
        if self.cache.isi is None:
            return None
        ev = WeatherCurrent(
            session_id=self.p.session_id, stale=basi, **self.cache.isi
        ).validate()
        self.p.terbit(
            topics.TOPIC_WEATHER_CURRENT,
            ev.to_json(),
            topics.QOS_WEATHER,
            topics.RETAIN_WEATHER,
        )
        return ev


def pilih_mode(mode: str, kunci: str | None) -> str:
    """Mode efektif. ``otomatis`` menjadi ``tomorrow`` hanya bila kunci tidak kosong."""
    if mode == "otomatis":
        return "tomorrow" if kunci else "simulasi"
    return mode


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", choices=MODE, help=f"bawaan dari {ENV_MODE}, atau mati")
    ap.add_argument(
        "--lokasi", help=f"lintang,bujur; lintang negatif ditulis --lokasi=-7.28,112.79 (bawaan dari {ENV_LOKASI})"
    )
    ap.add_argument("--interval-s", type=float, default=900.0)
    ap.add_argument("--cache", help="berkas JSON cache di luar repo (opsional)")
    ap.add_argument(
        "--detik", type=float, default=0.0, help="berhenti setelah N detik (0 = terus)"
    )
    tambah_argumen_broker(ap)
    args = ap.parse_args()
    mode = pilih_mode(
        mode_dari_env(ENV_MODE, MODE, "mati", args.mode), os.environ.get(ENV_KUNCI)
    )
    if mode == "mati":
        p = buat_penerbit(args, NAMA)
        p.hapus_retained(topics.TOPIC_WEATHER_CURRENT)
        p.tutup()
        log(NAMA, f"mode mati; cuaca retained dihapus. Set {ENV_MODE}=otomatis untuk menyalakan.")
        return
    log(NAMA, f"mode {mode}")
    if args.cache:
        from scripts.validasi._umum import pastikan_di_luar_repo

        pastikan_di_luar_repo(str(Path(args.cache).parent))
    if mode == "tomorrow":
        lat, lon = urai_lokasi(args.lokasi or os.environ.get(ENV_LOKASI))
        klien = KlienTomorrow(os.environ.get(ENV_KUNCI, ""), lat, lon)
    else:
        klien = KlienSimulasi()
    p = buat_penerbit(args, NAMA)
    p.hapus_retained(topics.TOPIC_WEATHER_CURRENT)
    lay = LayananCuaca(p, klien, Cache(args.cache, klien.sumber), args.interval_s)
    mulai = time.monotonic()
    try:
        while True:
            lay.siklus()
            sisa = args.detik - (time.monotonic() - mulai) if args.detik > 0 else None
            if sisa is not None and sisa <= 0:
                break
            time.sleep(
                min(args.interval_s, 60.0)
                if sisa is None
                else min(args.interval_s, 60.0, sisa)
            )
    except KeyboardInterrupt:
        log(NAMA, "dihentikan")
    finally:
        p.tutup()


if __name__ == "__main__":
    main()
