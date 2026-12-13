"""Fitur HRV dari sinyal pulsa (BVP kontak atau rPPG): puncak, IBI, domain waktu, domain frekuensi.

Urutan: sinyal difilter pada pita denyut (0,75-4 Hz, sama dengan jalur rPPG), diinterpolasi
kubik ke ``fs_puncak`` (bawaan 256 Hz) bila laju sampel lebih rendah, puncak dicari dengan jarak
minimum sesuai HR maksimum, IBI dihitung dari selisih waktu puncak, lalu IBI di luar rentang
fisiologis atau menyimpang dari median lokal dibuang. Pada 64 Hz satu sampel = 15,6 ms, sehingga
tanpa interpolasi waktu puncak terkuantisasi sebesar itu.

Fitur domain waktu: MeanNN, SDNN, RMSSD (ms), MeanHR, StdHR (bpm), dan SD2 Poincare (ms).
Fitur domain frekuensi: daya LF (0,04-0,15 Hz), HF (0,15-0,4 Hz) dalam ms^2, dan LF/HF, dari IBI
yang diinterpolasi 4 Hz lalu PSD Welch. Hanya dihitung bila window minimal ``min_lf_s`` (120 s).

Keputusan bimbingan 8 Des 2026: window HRV 120 detik dengan sembilan fitur (enam domain waktu dan
tiga domain frekuensi). Pilihan ``fitur_hrv`` di config: ``sembilan`` (bawaan) atau
``frekuensi_saja`` (LF, HF, LF/HF). Tafsiran kedua masih ditanyakan ke Bu Nada 14 Des.

``analisis_jendela`` selalu mengembalikan alasan bila jendela ditolak, agar penolakan bisa
dihitung per kelas dan per subjek.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from models.stc_rppg.constants import HR_BAND_HZ

_trapz = getattr(np, "trapezoid", None) or np.trapz

FITUR_WAKTU = ("mean_nn", "sdnn", "rmssd", "mean_hr", "std_hr", "sd2")
FITUR_FREKUENSI = ("lf", "hf", "lf_hf")
# Pilihan fitur_hrv di config. "frekuensi_saja" disediakan sampai Bu Nada memutuskan tafsiran
# catatan bimbingan minggu 13 ("pakai 3 parameter frekuensi saja").
PRESET_FITUR = {
    "sembilan": FITUR_WAKTU + FITUR_FREKUENSI,
    "frekuensi_saja": FITUR_FREKUENSI,
}
PITA_LF = (0.04, 0.15)
PITA_HF = (0.15, 0.40)


@dataclass
class SetelanHRV:
    ibi_min_ms: float = 333.0  # 180 bpm
    ibi_maks_ms: float = 1500.0  # 40 bpm
    # IBI yang berbeda lebih dari ambang ini terhadap median lokal dianggap puncak salah
    # atau puncak terlewat; ambang 20 persen umum dipakai untuk penyaring berbasis median.
    ambang_lokal: float = 0.20
    lebar_median: int = 5
    min_lf_s: float = 120.0
    fs_puncak: float | None = 256.0  # None = deteksi puncak pada laju sampel asli
    metode_frekuensi: str = "welch"  # welch | lombscargle
    fs_interpolasi: float = 4.0
    min_ibi_valid: float = 0.8  # proporsi IBI tersisa minimal agar jendela dipakai
    # Jendela ditolak bila puncak kurang dari proporsi ini terhadap jumlah denyut pada HR
    # terendah yang diizinkan (ibi_maks_ms); tanda puncak banyak terlewat.
    min_puncak_relatif: float = 0.8
    # Jarak minimum antarpuncak sebagai pecahan periode HR dominan jendela (mis. 0.6), agar
    # takik dikrotik tidak terhitung sebagai denyut. None = jarak tetap 1/4 detik (HR maks).
    jarak_relatif_hr: float | None = None
    # Hanya berlaku bersama jarak_relatif_hr. Bila True, f0/2 dipakai sebagai HR dominan hanya
    # bila deret harmoniknya lengkap (lihat frekuensi_dominan). False = aturan subharmonik lama.
    cek_harmonik: bool = False
    fitur: tuple[str, ...] = field(default=FITUR_WAKTU)

    def __post_init__(self):
        if self.metode_frekuensi not in ("welch", "lombscargle"):
            raise ValueError("metode_frekuensi harus 'welch' atau 'lombscargle'")
        tak_dikenal = [f for f in self.fitur if f not in FITUR_WAKTU + FITUR_FREKUENSI]
        if tak_dikenal:
            raise ValueError(f"Fitur tidak dikenal: {tak_dikenal}")
        if self.jarak_relatif_hr is not None and not 0.0 < self.jarak_relatif_hr < 1.0:
            raise ValueError(
                f"jarak_relatif_hr harus di antara 0 dan 1 (pecahan periode HR), "
                f"didapat {self.jarak_relatif_hr}."
            )


def filter_pulsa(x: np.ndarray, fs: float) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, [HR_BAND_HZ[0], HR_BAND_HZ[1]], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


PITA_F0 = (HR_BAND_HZ[0], 3.0)
RASIO_SUBHARMONIK = 0.2
# Ambang cek harmonik ditetapkan sebelum dilihat pada data V4, bukan disetel pada jendela uji.
RASIO_HARMONIK_KETIGA = 0.05


def frekuensi_dominan(
    x: np.ndarray, fs: float, pita=PITA_F0, cek_harmonik: bool = False
) -> float | None:
    """Frekuensi puncak PSD Welch di pita denyut (Hz), None bila sinyal terlalu pendek.

    Bila puncak PSD tertinggi mungkin harmonik kedua, f0 kandidat = puncak/2 dipakai.
    Dengan ``cek_harmonik``, kandidat itu juga harus punya energi di 3 x f0 (= 1,5 x puncak)
    sebesar minimal ``RASIO_HARMONIK_KETIGA`` dari energi di 2 x f0. Gelombang pulsa yang
    fundamentalnya f0 memberi deret harmonik f0, 2f0, 3f0; energi lain yang kebetulan jatuh
    di setengah puncak (gerak, napas cepat, kebocoran spektral) tidak punya komponen 3f0.
    Bila 3 x f0 di luar pita filter, cek dilewati dan aturan lama berlaku.
    """
    from scipy.signal import welch

    n = min(x.size, int(16 * fs))  # resolusi sekitar 0,06 Hz atau 4 bpm
    if n < int(4 * fs):
        return None
    f, p = welch(x, fs=fs, nperseg=n)
    m = (f >= pita[0]) & (f <= pita[1])
    if not m.any() or float(p[m].max()) <= 0.0:
        return None
    f0 = float(f[m][np.argmax(p[m])])
    # Gelombang dikrotik yang tinggi bisa membuat harmonik kedua lebih kuat dari fundamental,
    # dan jarak dari f0 yang salah justru meloloskan gelombang itu. Ambang 0,2 dipilih dari
    # pulsa sintetis (rasio fundamental/harmonik 0,27 pada gelombang kedua 70 persen).
    setengah = f0 / 2.0
    if setengah >= pita[0]:
        p_setengah = float(np.interp(setengah, f, p))
        if p_setengah >= RASIO_SUBHARMONIK * float(p[m].max()):
            ketiga = 3.0 * setengah
            if not cek_harmonik or ketiga > HR_BAND_HZ[1]:
                return setengah
            p_ketiga = float(np.interp(ketiga, f, p))
            if p_ketiga >= RASIO_HARMONIK_KETIGA * float(np.interp(f0, f, p)):
                return setengah
    return f0


def cari_puncak(
    x: np.ndarray, fs: float, f0: float | None = None, relatif: float | None = None
) -> np.ndarray:
    """Indeks puncak sistolik pada sinyal yang sudah difilter.

    Jarak minimum bawaan sesuai HR maksimum (4 Hz). Bila ``f0`` dan ``relatif`` diberikan,
    jarak dinaikkan menjadi ``relatif`` kali periode HR dominan, tidak pernah lebih kecil
    dari jarak bawaan.
    """
    from scipy.signal import find_peaks

    jarak = max(1, int(round(fs / HR_BAND_HZ[1])))
    if f0 and relatif:
        jarak = max(jarak, int(round(relatif * fs / f0)))
    # Prominence relatif terhadap sebaran sinyal agar tidak bergantung satuan BVP/rPPG.
    p, _ = find_peaks(x, distance=jarak, prominence=0.3 * float(np.std(x)))
    return p


def ibi_dari_puncak(puncak: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(waktu akhir tiap IBI dalam detik, IBI dalam ms)."""
    t = np.asarray(puncak, dtype=np.float64) / fs
    return t[1:], np.diff(t) * 1000.0


def saring_ibi(
    t: np.ndarray, ibi: np.ndarray, s: SetelanHRV
) -> tuple[np.ndarray, np.ndarray]:
    """Buang IBI di luar rentang fisiologis atau menyimpang dari median lokal."""
    ok = (ibi >= s.ibi_min_ms) & (ibi <= s.ibi_maks_ms)
    t, ibi = t[ok], ibi[ok]
    if ibi.size < 3:
        return t, ibi
    h = s.lebar_median // 2
    med = np.array([np.median(ibi[max(0, i - h) : i + h + 1]) for i in range(ibi.size)])
    ok = np.abs(ibi - med) <= s.ambang_lokal * med
    return t[ok], ibi[ok]


def fitur_waktu(ibi: np.ndarray) -> dict:
    d = np.diff(ibi)
    sdnn = float(ibi.std(ddof=1))
    # SD1^2 = SDSD^2 / 2 dan SD2^2 = 2 SDNN^2 - SD1^2 (Brennan dkk. 2001, plot Poincare).
    sd1_kuadrat = 0.5 * float(d.std(ddof=1)) ** 2 if d.size > 1 else 0.0
    hr = 60000.0 / ibi
    return {
        "mean_nn": float(ibi.mean()),
        "sdnn": sdnn,
        # RMSSD dari selisih berurutan setelah penyaringan; IBI yang dibuang di tengah
        # membuat dua IBI tak bersebelahan ikut diselisihkan, ditoleransi bila jarang.
        "rmssd": float(np.sqrt(np.mean(d**2))),
        "mean_hr": float(np.mean(hr)),
        "std_hr": float(hr.std(ddof=1)),
        "sd2": float(np.sqrt(max(2.0 * sdnn**2 - sd1_kuadrat, 0.0))),
    }


def _daya_pita(f: np.ndarray, p: np.ndarray, pita) -> float:
    m = (f >= pita[0]) & (f < pita[1])
    return float(_trapz(p[m], f[m])) if m.sum() > 1 else 0.0


def fitur_frekuensi(
    t: np.ndarray, ibi: np.ndarray, durasi_s: float, s: SetelanHRV
) -> dict:
    if durasi_s < s.min_lf_s:
        raise ValueError(
            f"Jendela {durasi_s:g} s lebih pendek dari min_lf_s {s.min_lf_s:g} s; LF/HF tidak dihitung. "
            "Pakai jendela lebih panjang atau keluarkan fitur frekuensi dari config."
        )
    if s.metode_frekuensi == "welch":
        from scipy.interpolate import CubicSpline
        from scipy.signal import welch

        tg = np.arange(t[0], t[-1], 1.0 / s.fs_interpolasi)
        y = CubicSpline(t, ibi)(tg)
        y = y - y.mean()
        nper = min(len(y), int(64 * s.fs_interpolasi))
        f, p = welch(
            y, fs=s.fs_interpolasi, nperseg=nper, noverlap=nper // 2, detrend="linear"
        )
    else:
        from scipy.signal import lombscargle

        f = np.linspace(0.01, 0.5, 491)
        y = ibi - ibi.mean()
        # Lomb-Scargle bekerja langsung pada IBI yang tidak berjarak sama (tanpa interpolasi).
        # Periodogramnya tak bersatuan; diskalakan agar luasnya pada 0,01-0,5 Hz sama dengan
        # varians IBI (ms^2), sehingga LF dan HF sebanding dengan Welch. LF/HF tidak
        # bergantung pada skala ini.
        pg = lombscargle(t, y, 2 * np.pi * f, precenter=False)
        luas = float(_trapz(pg, f))
        p = pg * (float(y.var()) / luas) if luas > 0 else np.zeros_like(pg)
    lf, hf = _daya_pita(f, p, PITA_LF), _daya_pita(f, p, PITA_HF)
    return {"lf": lf, "hf": hf, "lf_hf": lf / hf if hf > 0 else float("nan")}


ALASAN = (
    "sinyal_datar",
    "denyut_kurang",
    "ibi_di_luar_rentang",
    "artefak_median_lokal",
    "ibi_valid_kurang_dari_3",
)


@dataclass
class HasilJendela:
    fitur: dict | None
    alasan: str | None
    n_puncak: int
    n_ibi_awal: int
    n_luar_rentang: int
    n_artefak: int

    @property
    def valid(self) -> bool:
        return self.fitur is not None


def deteksi_puncak(x: np.ndarray, fs: float, s: SetelanHRV) -> tuple[np.ndarray, float]:
    """(waktu puncak dalam detik, laju sampel tempat puncak dicari)."""
    y = filter_pulsa(x, fs)
    f0 = frekuensi_dominan(y, fs, cek_harmonik=s.cek_harmonik) if s.jarak_relatif_hr else None
    if s.fs_puncak and fs < s.fs_puncak:
        from scipy.interpolate import CubicSpline

        t0 = np.arange(y.size) / fs
        tn = np.arange(0.0, t0[-1], 1.0 / s.fs_puncak)
        y, fs = CubicSpline(t0, y)(tn), float(s.fs_puncak)
    return cari_puncak(y, fs, f0, s.jarak_relatif_hr) / fs, fs


def analisis_jendela(x: np.ndarray, fs: float, s: SetelanHRV) -> HasilJendela:
    """Fitur satu jendela, atau alasan penolakan beserta hitungan tiap tahap penyaringan."""
    durasi = len(x) / fs
    butuh_frek = any(f in FITUR_FREKUENSI for f in s.fitur)
    if butuh_frek and durasi < s.min_lf_s:
        raise ValueError(
            f"Config meminta {[f for f in s.fitur if f in FITUR_FREKUENSI]} pada jendela "
            f"{durasi:g} s; minimal {s.min_lf_s:g} s (min_lf_s)."
        )
    if float(np.std(x)) < 1e-12:
        return HasilJendela(None, "sinyal_datar", 0, 0, 0, 0)
    tp, _ = deteksi_puncak(x, fs, s)
    t, ibi = tp[1:], np.diff(tp) * 1000.0
    n0 = int(ibi.size)
    if tp.size < 2:
        return HasilJendela(None, "sinyal_datar", int(tp.size), 0, 0, 0)
    if tp.size < s.min_puncak_relatif * durasi / (s.ibi_maks_ms / 1000.0):
        return HasilJendela(None, "denyut_kurang", int(tp.size), n0, 0, 0)
    dalam = (ibi >= s.ibi_min_ms) & (ibi <= s.ibi_maks_ms)
    n_luar = int((~dalam).sum())
    t2, ibi2 = saring_ibi(t, ibi, s)
    n_artefak = n0 - n_luar - int(ibi2.size)
    if ibi2.size < 3:
        return HasilJendela(
            None, "ibi_valid_kurang_dari_3", int(tp.size), n0, n_luar, n_artefak
        )
    if ibi2.size / n0 < s.min_ibi_valid:
        alasan = (
            "ibi_di_luar_rentang" if n_luar >= n_artefak else "artefak_median_lokal"
        )
        return HasilJendela(None, alasan, int(tp.size), n0, n_luar, n_artefak)
    out = fitur_waktu(ibi2)
    if butuh_frek:
        out.update(fitur_frekuensi(t2, ibi2, durasi, s))
    out["n_ibi"] = int(ibi2.size)
    out["proporsi_ibi_valid"] = float(ibi2.size / n0)
    return HasilJendela(out, None, int(tp.size), n0, n_luar, n_artefak)


def fitur_jendela(x: np.ndarray, fs: float, s: SetelanHRV) -> dict | None:
    """Fitur untuk satu jendela sinyal pulsa. None bila jendela ditolak (lihat analisis_jendela)."""
    return analisis_jendela(x, fs, s).fitur


CONFIG = Path(__file__).with_name("config.yaml")


def baca_config(path=None) -> dict:
    import yaml

    return yaml.safe_load(Path(path or CONFIG).read_text(encoding="utf-8"))


def fitur_config(h: dict) -> tuple[str, ...]:
    """Daftar fitur dari bagian ``hrv`` config: kunci ``fitur`` (daftar) menimpa ``fitur_hrv``."""
    if h.get("fitur"):
        return tuple(h["fitur"])
    nama = h.get("fitur_hrv", "sembilan")
    if nama not in PRESET_FITUR:
        raise ValueError(f"fitur_hrv harus salah satu dari {sorted(PRESET_FITUR)}, didapat {nama!r}")
    return PRESET_FITUR[nama]


def setelan_untuk(panjang_s: float, cfg: dict | None = None, **ganti) -> SetelanHRV:
    """SetelanHRV untuk satu panjang jendela: fitur frekuensi ikut hanya bila panjang >= min_lf_s."""
    h = dict((cfg or baca_config())["hrv"])
    h.update(ganti)
    min_lf = float(h["min_lf_s"])
    fitur = tuple(f for f in fitur_config(h) if f in FITUR_WAKTU or panjang_s >= min_lf)
    return SetelanHRV(
        ibi_min_ms=float(h["ibi_min_ms"]),
        ibi_maks_ms=float(h["ibi_maks_ms"]),
        ambang_lokal=float(h["ambang_lokal"]),
        min_ibi_valid=float(h["min_ibi_valid"]),
        min_lf_s=min_lf,
        fs_puncak=None if h.get("fs_puncak") is None else float(h["fs_puncak"]),
        metode_frekuensi=h["metode_frekuensi"],
        fitur=fitur,
        jarak_relatif_hr=None
        if h.get("jarak_relatif_hr") is None
        else float(h["jarak_relatif_hr"]),
        cek_harmonik=bool(h.get("cek_harmonik", False)),
    )
