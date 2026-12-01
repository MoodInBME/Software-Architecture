"""Diagnosa jarak puncak per jendela pada pulsa sintetis."""

import numpy as np

from models.stress import hrv as H
from scripts.validasi import v4_diagnosa_jarak as D
from tests.test_hrv import FS, _pulsa_dikrotik, pulsa


def test_diagnosa_mencatat_subharmonik_dan_jarak():
    s0, s1 = H.SetelanHRV(), H.SetelanHRV(jarak_relatif_hr=0.6)
    d = D.diagnosa(_pulsa_dikrotik(np.full(80, 1000.0)), FS, s0, s1)
    assert d["f0_welch_hz"] == 2.0 and d["f0_pilih_hz"] == 1.0 and d["subharmonik_dipakai"]
    assert d["jarak_opsi_s"] == 0.6 and d["n_puncak_nyala"] < d["n_puncak_mati"]
    b = D.diagnosa(pulsa(np.full(80, 800.0)), FS, s0, s1)
    assert not b["subharmonik_dipakai"] and b["n_puncak_mati"] == b["n_puncak_nyala"]
