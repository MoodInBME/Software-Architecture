"""Label stres tiga kelas dari fase protokol sesi laboratorium, dan aturan check-in.

Keputusan bimbingan 8 Des 2026:

* Normal/Rileks: istirahat awal dan lima menit terakhir pemulihan.
* Stres Ringan: fase tugas TSST plasebo (kontrol aktif tetap memicu stres, Linnig dkk.).
* Stres Akut: fase tugas TSST.
* VAS stres hanya cek manipulasi. Nilai VAS tidak pernah mengubah label.

Fase yang tidak masuk tiga kelas itu (persiapan, awal pemulihan) diberi label ``None`` dan
dikeluarkan dari training dan test. Sebuah window diberi label hanya bila seluruhnya berada
di dalam satu rentang berlabel; window yang melintasi batas fase dibuang, agar satu window
tidak bercampur kondisi.

Waktu dihitung dalam detik sejak awal fase pertama. Sinkronisasi jam ECG PC-80B dan Jetson
dilakukan sebelum fungsi ini dipanggil (lihat scripts/ecg/README.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

KELAS = ("Normal/Rileks", "Stres Ringan", "Stres Akut")
KONDISI = ("tsst", "plasebo")
CONFIG = Path(__file__).resolve().parents[1] / "config" / "protokol_lab.yaml"


def baca_config(path=None) -> dict:
    import yaml

    return yaml.safe_load(Path(path or CONFIG).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Rentang:
    mulai_s: float
    akhir_s: float
    kelas: str

    def memuat(self, a: float, b: float) -> bool:
        return self.mulai_s <= a and b <= self.akhir_s


def batas_fase(cfg: dict) -> dict[str, tuple[float, float]]:
    """{nama fase: (mulai_s, akhir_s)} dari urutan fase di config."""
    t, out = 0.0, {}
    for f in cfg["sesi_lab"]["fase"]:
        d = float(f["durasi_s"])
        if d <= 0:
            raise ValueError(f"durasi fase {f['nama']} harus positif")
        out[f["nama"]] = (t, t + d)
        t += d
    return out


def rentang_berlabel(kondisi: str, cfg: dict | None = None) -> list[Rentang]:
    """Rentang waktu berlabel untuk satu sesi ``tsst`` atau ``plasebo``."""
    if kondisi not in KONDISI:
        raise ValueError(f"kondisi harus salah satu dari {KONDISI}, didapat {kondisi!r}")
    cfg = cfg or baca_config()
    lab = cfg["sesi_lab"]
    b = batas_fase(cfg)
    out = [Rentang(*b[n], KELAS[0]) for n in lab["normal_dari"]]
    a_pul, z_pul = b["pemulihan"]
    akhir = float(lab["pemulihan_akhir_s"])
    if akhir > z_pul - a_pul:
        raise ValueError("pemulihan_akhir_s lebih panjang dari fase pemulihan")
    out.append(Rentang(z_pul - akhir, z_pul, KELAS[0]))
    kelas_tugas = KELAS[2] if kondisi == "tsst" else KELAS[1]
    out += [Rentang(*b[n], kelas_tugas) for n in lab["fase_tugas"]]
    return sorted(out, key=lambda r: r.mulai_s)


def label_window(
    mulai_s: float, akhir_s: float, kondisi: str, cfg: dict | None = None
) -> str | None:
    """Kelas window [mulai_s, akhir_s), atau None bila tidak seluruhnya di satu rentang."""
    if akhir_s <= mulai_s:
        raise ValueError("akhir_s harus lebih besar dari mulai_s")
    for r in rentang_berlabel(kondisi, cfg):
        if r.memuat(mulai_s, akhir_s):
            return r.kelas
    return None


def label_sesi(kondisi: str) -> int:
    """Label biner sesi untuk fusi data primer: TSST = 1, plasebo = 0."""
    if kondisi not in KONDISI:
        raise ValueError(f"kondisi harus salah satu dari {KONDISI}, didapat {kondisi!r}")
    return int(kondisi == "tsst")


def cek_manipulasi(vas_tugas: float, vas_awal: float) -> bool:
    """True bila VAS stres naik dari istirahat awal ke fase tugas. Tidak mengubah label."""
    return float(vas_tugas) > float(vas_awal)


def checkin_cukup(n_valid: int, cfg: dict | None = None) -> bool:
    """Partisipan masuk analisis check-in bila check-in valid minimal ``min_checkin_valid``."""
    cfg = cfg or baca_config()
    return int(n_valid) >= int(cfg["checkin"]["min_checkin_valid"])


def hari_panas(cfg: dict | None = None) -> list[int]:
    cfg = cfg or baca_config()
    c = cfg["checkin"]
    hari = [int(h) for h in c["panas_hari"]]
    if len(hari) != 5 or not all(1 <= h <= int(c["durasi_hari"]) for h in hari):
        raise ValueError("panas_hari harus lima hari di dalam durasi_hari")
    return hari
