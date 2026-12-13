"""Bagian bersama layanan: penerbit MQTT atau memori, argumen broker, dan bendera lingkungan.

Kredensial broker dan kunci API hanya dibaca dari variabel lingkungan, tidak pernah dari
argumen baris perintah (tercatat di riwayat shell) atau berkas di repo.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Callable, Protocol

ENV_MQTT_USER = "MOODIN_MQTT_USER"
ENV_MQTT_PASS = "MOODIN_MQTT_PASS"


class Penerbit(Protocol):
    session_id: str

    def terbit(
        self, topik: str, payload: str, qos: int, retain: bool = False
    ) -> None: ...

    def langgan(
        self, topik: str, qos: int, callback: Callable[[str], None]
    ) -> None: ...

    def hapus_retained(self, topik: str) -> None: ...

    def tutup(self) -> None: ...


class PenerbitMemori:
    """Pengganti broker untuk uji dan simulasi tanpa mosquitto.

    Pesan yang diterbitkan ke topik yang dilanggan langsung diteruskan ke callback-nya,
    sehingga alur UI ke layanan bisa diuji dalam satu proses. ``cetak`` menulis tiap pesan
    sebagai satu baris JSON ke stdout.
    """

    def __init__(self, session_id: str, cetak: bool = False):
        self.session_id = session_id
        self.cetak = cetak
        self.pesan: list[tuple[str, dict, int, bool]] = []
        self.retained: dict[str, str] = {}
        self._cb: dict[str, list[Callable[[str], None]]] = {}
        self._kunci = threading.Lock()

    def terbit(self, topik: str, payload: str, qos: int, retain: bool = False) -> None:
        with self._kunci:
            self.pesan.append((topik, json.loads(payload), qos, retain))
            if retain:
                self.retained[topik] = payload
            cb = list(self._cb.get(topik, ()))
        if self.cetak:
            print(
                json.dumps(
                    {
                        "topik": topik,
                        "qos": qos,
                        "retain": retain,
                        "isi": json.loads(payload),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        for f in cb:
            f(payload)

    def langgan(self, topik: str, qos: int, callback: Callable[[str], None]) -> None:
        with self._kunci:
            self._cb.setdefault(topik, []).append(callback)
            lama = self.retained.get(topik)
        if lama is not None:
            callback(lama)

    def hapus_retained(self, topik: str) -> None:
        with self._kunci:
            self.retained.pop(topik, None)

    def dari(self, topik: str) -> list[dict]:
        return [isi for t, isi, _, _ in self.pesan if t == topik]

    def tutup(self) -> None:
        return None


class PenerbitMqtt:
    """Pembungkus ``MoodInMqttClient`` dengan antarmuka ``Penerbit``."""

    def __init__(self, nama_layanan: str, host: str, port: int):
        from communication.mqtt_client import MoodInMqttClient

        self._c = MoodInMqttClient(
            service_name=nama_layanan,
            host=host,
            port=port,
            username=os.environ.get(ENV_MQTT_USER) or None,
            password=os.environ.get(ENV_MQTT_PASS) or None,
            client_id=f"{nama_layanan}-{os.getpid()}",
        )
        self.session_id = self._c.session_id
        try:
            self._c.connect()
        except OSError as e:
            raise SystemExit(
                f"Broker MQTT {host}:{port} tidak bisa dihubungi ({e}). Jalankan mosquitto, "
                "atau pakai --tanpa-broker untuk simulasi tanpa broker."
            ) from e

    def terbit(self, topik: str, payload: str, qos: int, retain: bool = False) -> None:
        self._c.publish_json(topik, payload, qos, retain)

    def langgan(self, topik: str, qos: int, callback: Callable[[str], None]) -> None:
        self._c.subscribe(topik, qos, callback)

    def hapus_retained(self, topik: str) -> None:
        # Payload kosong dengan retain=True menghapus pesan retained di broker (MQTT 3.1.1, 3.3.1.3).
        self._c.client.publish(topik, b"", qos=1, retain=True)

    def tutup(self) -> None:
        self._c.disconnect()


def tambah_argumen_broker(ap) -> None:
    ap.add_argument(
        "--broker", default="localhost:1883", help="host:port broker lokal (ADR-10)"
    )
    ap.add_argument(
        "--tanpa-broker",
        action="store_true",
        help="tidak menyambung ke broker; tiap pesan dicetak sebagai satu baris JSON",
    )


def buat_penerbit(args, nama_layanan: str) -> Penerbit:
    if args.tanpa_broker:
        from communication.contracts import new_session_id

        return PenerbitMemori(new_session_id(), cetak=True)
    host, _, port = args.broker.rpartition(":")
    if not host or not port.isdigit():
        raise SystemExit(
            f"--broker {args.broker!r}: tulis host:port, mis. localhost:1883."
        )
    return PenerbitMqtt(nama_layanan, host, int(port))


def mode_dari_env(
    nama_env: str, pilihan: tuple[str, ...], bawaan: str, argumen: str | None
) -> str:
    """Argumen baris perintah menang atas variabel lingkungan; nilai tak dikenal ditolak."""
    nilai = (argumen or os.environ.get(nama_env) or bawaan).strip().lower()
    if nilai not in pilihan:
        raise SystemExit(
            f"Mode {nilai!r} tidak dikenal untuk {nama_env}. Pilihan: {', '.join(pilihan)}."
        )
    return nilai


def log(nama: str, pesan: str) -> None:
    print(f"[{nama}] {pesan}", file=sys.stderr, flush=True)
