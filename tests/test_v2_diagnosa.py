import numpy as np

from scripts.validasi.v2_diagnosa import matriks, va_per_kelas


def test_matriks_baris_label_kolom_prediksi():
    lab = np.array([0, 0, 1, 4, 4, 4])
    pre = np.array([0, 2, 1, 4, 2, 2])
    m = matriks(lab, pre)
    assert m.shape == (5, 5)
    assert m.sum() == lab.size
    assert m[0, 0] == 1 and m[0, 2] == 1
    assert m[4, 2] == 2 and m[4, 4] == 1
    # Kategori 3 tidak muncul di label: barisnya nol.
    assert m[3].sum() == 0


def test_va_per_kelas_kosong_jadi_none():
    lab = np.array([0, 0, 2])
    va = np.array([[0.4, 0.2], [0.6, 0.4], [-0.5, -0.5]])
    hasil = va_per_kelas(lab, va, ["A", "B", "C", "D", "E"])
    assert hasil["A"] == [0.5, 0.3]
    assert hasil["B"] is None
    assert hasil["C"] == [-0.5, -0.5]
