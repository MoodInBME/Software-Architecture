"""Format kamera: C920 wajah dibuka YUYV 640x480 30 FPS lewat V4L2 (sesi 20, ISU-180)."""

import pytest

from layanan import gestur
from layanan.gestur import FOURCC_WAJAH, KameraOpenCV, SpesKamera, fourcc_teks


def _kode(teks):
    return sum(ord(c) << (8 * i) for i, c in enumerate(teks))


class Cv2Palsu:
    CAP_V4L2 = 200
    CAP_GSTREAMER = 1800
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_PROP_FPS = 5
    CAP_PROP_FOURCC = 6

    def __init__(self, driver_fourcc=None):
        self.dibuat = []
        self.driver_fourcc = (
            driver_fourcc  # format yang dipaksa driver, mis. jatuh ke MJPG
        )

    @staticmethod
    def VideoWriter_fourcc(*c):
        return _kode("".join(c))

    def VideoCapture(self, sumber, backend=None):
        cap = CapPalsu(self, sumber, backend)
        self.dibuat.append(cap)
        return cap


class CapPalsu:
    def __init__(self, cv2, sumber, backend):
        self.cv2, self.sumber, self.backend = cv2, sumber, backend
        self.nilai = {cv2.CAP_PROP_FOURCC: float(_kode("MJPG"))}
        self.set_urut = []
        self.dilepas = False

    def set(self, prop, val):
        self.set_urut.append(prop)
        self.nilai[prop] = float(val)
        return True

    def get(self, prop):
        if prop == self.cv2.CAP_PROP_FOURCC and self.cv2.driver_fourcc:
            return float(_kode(self.cv2.driver_fourcc))
        return self.nilai.get(prop, 0.0)

    def isOpened(self):
        return True

    def release(self):
        self.dilepas = True


def test_fourcc_teks():
    assert fourcc_teks(float(_kode("YUYV"))) == "YUYV"
    assert fourcc_teks(1196444237.0) == "MJPG"


def test_kamera_wajah_yuyv_v4l2_di_linux():
    cv = Cv2Palsu()
    k = KameraOpenCV(
        SpesKamera("webcam", 0),
        640,
        480,
        30,
        fourcc=FOURCC_WAJAH,
        wajib_fourcc=True,
        cv2_mod=cv,
        platform="linux",
    )
    cap = cv.dibuat[0]
    assert cap.backend == cv.CAP_V4L2
    assert FOURCC_WAJAH == "YUYV"
    # FOURCC diminta sebelum ukuran, agar driver memilih mode YUYV 640x480.
    assert cap.set_urut[0] == cv.CAP_PROP_FOURCC
    assert k.format_nyata == {
        "fourcc": "YUYV",
        "lebar": 640,
        "tinggi": 480,
        "fps": 30.0,
    }


def test_kamera_wajah_berhenti_bila_driver_jatuh_ke_mjpg():
    cv = Cv2Palsu(driver_fourcc="MJPG")
    with pytest.raises(SystemExit, match="MJPG"):
        KameraOpenCV(
            SpesKamera("webcam", 0),
            640,
            480,
            30,
            fourcc="YUYV",
            wajib_fourcc=True,
            cv2_mod=cv,
            platform="linux",
        )
    assert cv.dibuat[0].dilepas


def test_windows_hanya_meminta_format():
    cv = Cv2Palsu(driver_fourcc="MJPG")
    k = KameraOpenCV(
        SpesKamera("webcam", 0),
        640,
        480,
        30,
        fourcc="YUYV",
        wajib_fourcc=True,
        cv2_mod=cv,
        platform="win32",
    )
    assert cv.dibuat[0].backend is None
    assert k.format_nyata["fourcc"] == "MJPG"  # dicatat, tidak dihentikan


def test_gestur_tanpa_fourcc_tidak_mengubah_format():
    cv = Cv2Palsu()
    KameraOpenCV(SpesKamera("webcam", 1), 640, 480, 30, cv2_mod=cv, platform="linux")
    assert cv.CAP_PROP_FOURCC not in cv.dibuat[0].set_urut


def test_csi_lewat_gstreamer_tanpa_fourcc():
    cv = Cv2Palsu()
    k = KameraOpenCV(
        SpesKamera("csi", 0), 1280, 720, 60, fourcc="YUYV", cv2_mod=cv, platform="linux"
    )
    cap = cv.dibuat[0]
    assert (
        cap.backend == cv.CAP_GSTREAMER and "nvarguscamerasrc sensor-id=0" in cap.sumber
    )
    assert cap.set_urut == [] and k.format_nyata is None


def test_csi_meminta_mode_sensor_tanpa_potong():
    cv = Cv2Palsu()
    KameraOpenCV(SpesKamera("csi", 0), 640, 480, 30, cv2_mod=cv, platform="linux")
    pipa = cv.dibuat[0].sumber
    assert "width=1640,height=1232,framerate=30/1" in pipa
    assert "format=BGRx,width=640,height=480" in pipa


def test_inferensi_meminta_yuyv_wajib():
    import inspect

    from layanan import inferensi

    src = inspect.getsource(inferensi)
    assert "fourcc=FOURCC_WAJAH" in src and "wajib_fourcc=True" in src
    assert gestur.FOURCC_WAJAH == "YUYV"
