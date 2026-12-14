"""Uji ujung ke ujung: mosquitto lokal, layanan inferensi mode sim, dan urutan pesan rekaman.

Langkah:
  1. jalankan ``mosquitto`` pada port bebas (hanya localhost), bila belum ada ``--broker``;
  2. jalankan ``python -m layanan.inferensi --mode sim --durasi <D>`` sebagai proses terpisah;
  3. putar ulang ``tests/data/urutan_uji_pendahuluan.jsonl`` (cuaca retained, gestur, suara,
     ``start_session``) dengan jeda rekaman;
  4. pelanggan "UI tiruan" mencatat semua pesan ``moodin/#`` dan memeriksa:
     setiap payload lolos kontrak (2.2.0, atau 2.1.0 dari rekaman lama), cuaca retained diterima pelanggan
     yang tersambung belakangan, ``signal/quality`` muncul selama fase ukur, dan tepat satu
     ``inference/result`` bertanda ``simulated: true`` datang sesudah ``start_session``.

Isi rekaman sintetis (tidak ada data peserta). Keluar dengan kode 0 bila semua cek lulus.

    python scripts/e2e_putar_ulang.py
    python scripts/e2e_putar_ulang.py --broker localhost:1883   # broker yang sudah berjalan
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from communication import contracts, topics  # noqa: E402

KELAS = {
    topics.TOPIC_INFERENCE_RESULT: contracts.InferenceResult,
    topics.TOPIC_SIGNAL_QUALITY: contracts.SignalQuality,
    topics.TOPIC_UI_COMMAND: contracts.UiCommand,
    topics.TOPIC_GESTURE_EVENT: contracts.GestureEvent,
    topics.TOPIC_VOICE_REQUEST: contracts.VoiceRequest,
    topics.TOPIC_VOICE_EVENT: contracts.VoiceEvent,
    topics.TOPIC_WEATHER_CURRENT: contracts.WeatherCurrent,
    topics.TOPIC_PRESENCE: contracts.Presence,
}
REKAMAN = REPO / "tests/data/urutan_uji_pendahuluan.jsonl"


def port_bebas() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tunggu_port(host: str, port: int, batas_s: float = 10.0) -> None:
    akhir = time.monotonic() + batas_s
    while time.monotonic() < akhir:
        with socket.socket() as s:
            if s.connect_ex((host, port)) == 0:
                return
        time.sleep(0.1)
    raise SystemExit(f"Broker {host}:{port} tidak siap dalam {batas_s} s")


class Pelanggan:
    def __init__(self, host: str, port: int, nama: str):
        import paho.mqtt.client as mqtt

        self.pesan: list[tuple[float, str, dict, bool]] = []
        self._k = threading.Lock()
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=nama)
        self.c.on_message = self._msg
        self.c.connect(host, port)
        self.c.subscribe("moodin/#", qos=1)
        self.c.loop_start()

    def _msg(self, _c, _u, m):
        with self._k:
            self.pesan.append(
                (time.monotonic(), m.topic, json.loads(m.payload), bool(m.retain))
            )

    def tutup(self):
        self.c.loop_stop()
        self.c.disconnect()


def periksa(pesan: list, t_mulai: float) -> list[str]:
    gagal = []
    for _t, topik, isi, _r in pesan:
        kelas = KELAS.get(topik)
        if kelas is None:
            gagal.append(f"topik di luar kontrak: {topik}")
            continue
        try:
            kelas.from_json(json.dumps(isi))
        except (ValueError, TypeError, KeyError) as e:
            gagal.append(f"{topik} tidak lolos kontrak: {e}")
        if isi.get("schema_version") not in ("2.1.0", topics.CONTRACT_VERSION):
            gagal.append(f"{topik} schema_version {isi.get('schema_version')}")
    hasil = [p for p in pesan if p[1] == topics.TOPIC_INFERENCE_RESULT]
    if len(hasil) != 1:
        gagal.append(f"inference/result diterima {len(hasil)} kali, harap 1")
    elif hasil[0][0] < t_mulai or hasil[0][2].get("simulated") is not True:
        gagal.append(
            "inference/result datang sebelum start_session atau tidak bertanda simulasi"
        )
    if not [
        p for p in pesan if p[1] == topics.TOPIC_SIGNAL_QUALITY and p[0] >= t_mulai
    ]:
        gagal.append("tidak ada signal/quality selama fase ukur")
    return gagal


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--broker",
        help="host:port broker yang sudah berjalan; bawaan mosquitto sementara",
    )
    ap.add_argument(
        "--durasi", type=float, default=6.0, help="fase ukur layanan inferensi (s)"
    )
    args = ap.parse_args()

    proses = []
    if args.broker:
        host, port = args.broker.rsplit(":", 1)[0], int(args.broker.rsplit(":", 1)[1])
    else:
        if shutil.which("mosquitto") is None:
            raise SystemExit(
                "mosquitto tidak ditemukan di PATH; pasang atau beri --broker."
            )
        host, port = "127.0.0.1", port_bebas()
        proses.append(
            subprocess.Popen(
                ["mosquitto", "-p", str(port)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        )
    try:
        tunggu_port(host, port)
        proses.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "layanan.inferensi",
                    "--mode",
                    "sim",
                    "--durasi",
                    str(args.durasi),
                    "--broker",
                    f"{host}:{port}",
                    "--detik",
                    str(args.durasi + 30),
                ],
                cwd=REPO,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        )
        ui = Pelanggan(host, port, "e2e-ui")
        import paho.mqtt.client as mqtt

        pub = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="e2e-putar")
        pub.connect(host, port)
        pub.loop_start()
        time.sleep(2.0)  # beri waktu layanan inferensi berlangganan ui/command
        t_mulai = None
        for baris in REKAMAN.read_text(encoding="utf-8").splitlines():
            if not baris.strip():
                continue
            r = json.loads(baris)
            time.sleep(r["jeda_s"])
            isi = {
                "schema_version": topics.CONTRACT_VERSION,
                "session_id": "e2e",
                **r["isi"],
                "ts": int(time.time() * 1000),
            }
            if (
                r["topik"] == topics.TOPIC_UI_COMMAND
                and isi.get("command") == "start_session"
            ):
                t_mulai = time.monotonic()
            pub.publish(
                r["topik"],
                json.dumps(isi),
                qos=r.get("qos", 1),
                retain=r.get("retain", False),
            ).wait_for_publish()
        akhir = time.monotonic() + args.durasi + 15
        while time.monotonic() < akhir and not any(
            p[1] == topics.TOPIC_INFERENCE_RESULT for p in ui.pesan
        ):
            time.sleep(0.2)
        time.sleep(0.5)
        telat = Pelanggan(host, port, "e2e-telat")
        time.sleep(1.0)
        gagal = periksa(ui.pesan, t_mulai or 0.0)
        if not any(p[1] == topics.TOPIC_WEATHER_CURRENT and p[3] for p in telat.pesan):
            gagal.append("pelanggan telat tidak menerima cuaca retained")
        ui.tutup()
        telat.tutup()
        pub.loop_stop()
        pub.disconnect()
        ringkas = {
            "pesan_diterima": len(ui.pesan),
            "per_topik": {
                t: sum(1 for p in ui.pesan if p[1] == t)
                for t in sorted({p[1] for p in ui.pesan})
            },
            "gagal": gagal,
        }
        print(json.dumps(ringkas, ensure_ascii=False, indent=1))
        sys.exit(1 if gagal else 0)
    finally:
        for p in reversed(proses):
            p.terminate()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
