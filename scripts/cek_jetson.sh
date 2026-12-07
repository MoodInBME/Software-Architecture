#!/usr/bin/env bash
# Laporan keadaan Jetson untuk MoodIn: hanya membaca, tidak mengubah sistem.
#
# Pakai (di Jetson, sesudah venv diaktifkan bila ingin memeriksa venv itu):
#   bash scripts/cek_jetson.sh [python] [folder_keluaran]
#   bawaan: python3 yang aktif, ~/moodin_runs/jetson
#
# Laporan ditulis ke <folder_keluaran>/cek_jetson_<waktu>.txt dan juga dicetak.
# Skrip tidak membuka kamera, tidak menyimpan frame, dan tidak membaca kunci API.
# Setiap pemeriksaan berdiri sendiri: kegagalan satu bagian tidak menghentikan
# bagian lain. Baris yang diawali "MASALAH:" perlu ditindaklanjuti (lihat
# Hardware-Connections docs/runbook-jetson.md, bagian penanganan masalah).
set -u

PY="${1:-python3}"
KELUAR="${2:-$HOME/moodin_runs/jetson}"
mkdir -p "$KELUAR"
LAPORAN="$KELUAR/cek_jetson_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee "$LAPORAN") 2>&1

bagian() { printf '\n===== %s =====\n' "$1"; }
masalah() { printf 'MASALAH: %s\n' "$1"; }
ada() { command -v "$1" >/dev/null 2>&1; }

bagian "1. Sistem"
date -Is
uname -srm
[ -r /etc/nv_tegra_release ] && head -n1 /etc/nv_tegra_release || masalah "/etc/nv_tegra_release tidak terbaca"
if ada lsb_release; then lsb_release -ds; fi
dpkg-query -W -f='${Package} ${Version}\n' nvidia-jetpack 2>/dev/null || echo "paket nvidia-jetpack tidak terpasang (metapaket opsional)"
uptime -p

bagian "2. CUDA, cuDNN, TensorRT, OpenCV dari apt"
for p in /usr/local/cuda*/bin/nvcc; do [ -x "$p" ] && echo "$p: $("$p" --version | tail -n1)"; done
ls -d /usr/local/cuda* 2>/dev/null || echo "tidak ada /usr/local/cuda*"
dpkg-query -W -f='${Package} ${Version}\n' 2>/dev/null \
  | grep -E '^(cuda-toolkit|libcudnn[0-9]*|tensorrt|libnvinfer[0-9]+|libopencv-core[0-9.]*|nvidia-opencv|python3-opencv|python3-dlib) ' \
  || echo "tidak ada paket yang cocok"
[ -x /usr/src/tensorrt/bin/trtexec ] && echo "trtexec: /usr/src/tensorrt/bin/trtexec" || echo "trtexec tidak ditemukan di /usr/src/tensorrt/bin"
ls "$HOME"/cuda_*.run 2>/dev/null && echo "Catatan: berkas pemasang CUDA .run ada di home; jangan dijalankan di Jetson (CUDA berasal dari JetPack)."

bagian "3. Mode daya, suhu, memori, disk"
if ada nvpmodel; then nvpmodel -q 2>/dev/null || sudo -n nvpmodel -q 2>/dev/null || echo "nvpmodel -q butuh sudo"; fi
grep -h "POWER_MODEL ID" /etc/nvpmodel.conf 2>/dev/null
for z in /sys/class/thermal/thermal_zone*; do
  [ -r "$z/temp" ] && printf '%s %s C\n' "$(cat "$z/type")" "$(( $(cat "$z/temp") / 1000 ))"
done
free -h
swapon --show 2>/dev/null
df -h "$HOME" | tail -n1
avail_kb=$(df -Pk "$HOME" | awk 'NR==2 {print $4}')
[ "${avail_kb:-0}" -lt 5242880 ] && masalah "ruang disk kosong di home kurang dari 5 GB"

bagian "4. Kamera"
ls -l /dev/video* 2>/dev/null || masalah "tidak ada /dev/video*"
if ada v4l2-ctl; then v4l2-ctl --list-devices 2>/dev/null; else masalah "v4l2-ctl belum terpasang (sudo apt install v4l-utils)"; fi
(journalctl -k -b --no-pager 2>/dev/null || sudo -n dmesg 2>/dev/null) | grep -iE 'imx477|imx219' | tail -n 6
systemctl is-active nvargus-daemon 2>/dev/null | sed 's/^/nvargus-daemon: /'
pgrep -a gst-launch-1.0 && masalah "masih ada gst-launch-1.0 berjalan; kamera CSI bisa terkunci"

bagian "5. Layar"
echo "XDG_SESSION_TYPE=${XDG_SESSION_TYPE:-?} DISPLAY=${DISPLAY:-?}"
if ada xrandr && [ -n "${DISPLAY:-}" ]; then
  xrandr --query | grep -E ' connected|\*' | head -n 6
else
  echo "xrandr tidak bisa dipakai di terminal ini (tanpa DISPLAY)"
fi

bagian "6. Broker MQTT"
systemctl is-active mosquitto 2>/dev/null | sed 's/^/mosquitto: /' || true
if ada ss; then ss -ltn 2>/dev/null | grep -E ':1883\b' || echo "port 1883 tidak mendengarkan"; fi

bagian "7. Python dan paket ($PY)"
"$PY" - <<'PYEOF'
import importlib, importlib.metadata as md, sys

def baris(nama, isi):
    print(f"{nama:<14}: {isi}")

def masalah(teks):
    print(f"MASALAH: {teks}")

baris("python", f"{sys.version.split()[0]} {sys.executable}")
baris("venv", "ya" if sys.prefix != sys.base_prefix else "tidak (python sistem)")

for dist in ("opencv-python", "opencv-contrib-python", "opencv-python-headless", "opencv-contrib-python-headless"):
    try:
        v = md.version(dist)
    except md.PackageNotFoundError:
        continue
    masalah(f"{dist} {v} terpasang lewat pip; versi ini tanpa GStreamer dan menutupi OpenCV apt")

try:
    import numpy
    baris("numpy", f"{numpy.__version__} {numpy.__file__}")
    if int(numpy.__version__.split(".")[0]) >= 2:
        masalah("numpy 2.x; OpenCV dan SciPy dari apt Ubuntu 24.04 dibangun untuk numpy 1.x")
except ImportError as e:
    masalah(f"numpy tidak bisa diimpor: {e}")

try:
    import cv2
    info = cv2.getBuildInformation()
    gst = any(l.strip().startswith("GStreamer:") and "YES" in l for l in info.splitlines())
    baris("opencv", f"{cv2.__version__} {cv2.__file__}")
    baris("gstreamer", "YES" if gst else "NO")
    baris("FaceDetectorYN", "ada" if hasattr(cv2, "FaceDetectorYN") else "tidak ada")
    if not gst:
        masalah("OpenCV tanpa GStreamer: kamera CSI (csi:N) tidak bisa dibuka")
except ImportError as e:
    masalah(f"cv2 tidak bisa diimpor: {e}")

# Paket yang di Jetson harus berasal dari apt (/usr/lib/python3), bukan pip di venv.
for nama in ("numpy", "scipy", "cv2"):
    try:
        m = importlib.import_module(nama)
    except ImportError:
        continue
    if not str(getattr(m, "__file__", "")).startswith("/usr/lib/python3"):
        masalah(f"{nama} dimuat dari {m.__file__}, bukan dari apt; hapus dari venv (pip uninstall)")
for nama in ("jax", "jaxlib"):
    try:
        importlib.import_module(nama)
        masalah(f"{nama} terpasang di venv; tidak dibutuhkan, biasanya ikut mediapipe tanpa --no-deps")
    except ImportError:
        pass

for nama in ("scipy", "dlib", "onnxruntime", "paho.mqtt", "mediapipe", "torch"):
    try:
        m = importlib.import_module(nama)
    except ImportError as e:
        baris(nama, f"tidak terpasang ({e.__class__.__name__})")
        continue
    v = getattr(m, "__version__", "?")
    if nama == "onnxruntime":
        v = f"{v} penyedia={m.get_available_providers()}"
    if nama == "torch":
        cuda = getattr(m.version, "cuda", None)
        arsitektur = m.cuda.get_arch_list() if cuda else []
        v = f"{v} cuda={cuda} arsitektur={arsitektur}"
        if cuda and "sm_87" not in arsitektur:
            print("CATATAN: torch tidak membawa kernel sm_87 (Orin); layanan baru tidak memerlukan torch")
    baris(nama, v)
PYEOF

bagian "8. Folder repo"
for d in "$HOME"/MoodIn/* "$HOME"/MoodIn_Software "$HOME"/MoodIn_Interface; do
  [ -d "$d/.git" ] || continue
  printf '%s | %s | %s | ubah=%s\n' "$d" \
    "$(git -C "$d" rev-parse --abbrev-ref HEAD 2>/dev/null)" \
    "$(git -C "$d" log -1 --format='%h %cs %s' 2>/dev/null)" \
    "$(git -C "$d" status --porcelain 2>/dev/null | wc -l)"
done

bagian "9. Model di luar repo"
ls -l "$HOME"/models "$HOME"/moodin_runs/onnx 2>/dev/null || echo "folder ~/models atau ~/moodin_runs/onnx belum ada"

printf '\nLaporan: %s\n' "$LAPORAN"
grep -c '^MASALAH:' "$LAPORAN" | sed 's/^/Jumlah MASALAH: /'
