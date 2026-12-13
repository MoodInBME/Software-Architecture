"""Label stres dari fase protokol dan aturan check-in (keputusan bimbingan 8 Des)."""

import pytest

from data import protokol_lab as P


def test_batas_fase_berurutan_total_35_menit():
    b = P.batas_fase(P.baca_config())
    assert b["istirahat_awal"] == (0.0, 300.0)
    assert b["tugas_bicara"] == (600.0, 900.0)
    assert b["pemulihan"] == (1200.0, 1800.0)


@pytest.mark.parametrize(
    "a,z,kondisi,kelas",
    [
        (0, 120, "tsst", "Normal/Rileks"),
        (650, 770, "tsst", "Stres Akut"),
        (650, 770, "plasebo", "Stres Ringan"),
        (950, 1070, "plasebo", "Stres Ringan"),
        (1600, 1720, "tsst", "Normal/Rileks"),
        (300, 420, "tsst", None),  # persiapan tidak berlabel
        (1250, 1370, "tsst", None),  # awal pemulihan tidak berlabel
        # Window melintasi batas bicara-aritmetika dibuang walau kedua fase berkelas sama.
        (840, 960, "tsst", None),
    ],
)
def test_label_window(a, z, kondisi, kelas):
    assert P.label_window(a, z, kondisi) == kelas


def test_label_sesi_biner_dan_kondisi_salah():
    assert P.label_sesi("tsst") == 1 and P.label_sesi("plasebo") == 0
    with pytest.raises(ValueError):
        P.label_sesi("kontrol")


def test_vas_hanya_cek_manipulasi():
    assert P.cek_manipulasi(60, 20) and not P.cek_manipulasi(20, 20)
    # Label tetap dari fase, apa pun VAS.
    assert P.label_window(650, 770, "tsst") == "Stres Akut"


def test_checkin_30_hari_15_valid_panas_lima_kali():
    cfg = P.baca_config()
    assert cfg["checkin"]["durasi_hari"] == 30 and cfg["checkin"]["fase_ukur_s"] == 120
    assert not P.checkin_cukup(14) and P.checkin_cukup(15)
    assert len(P.hari_panas()) == 5
