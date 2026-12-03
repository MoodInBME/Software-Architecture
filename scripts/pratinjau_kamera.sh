#!/usr/bin/env bash
# Pratinjau langsung kamera Jetson MoodIn, disusun vertikal untuk layar potret.
#
# Pakai (di Jetson, dari sesi desktop X11):
#   bash scripts/pratinjau_kamera.sh [--kamera imx477,imx219,c920] [--lebar 960]
#        [--imx477-id 0] [--imx219-id 1] [--c920 /dev/videoN] [--detik 0] [--sink xvimagesink]
#
# Bawaan: ketiga kamera, lebar ubin 960 px, sensor-id 0 untuk IMX477 dan 1 untuk IMX219
# (urutan yang terbaca di Jetson pada 3 Desember 2026), C920 dicari dari nama di
# `v4l2-ctl --list-devices`. Tinggi ubin mengikuti rasio sensor (16:9 atau 4:3) agar
# gambar tidak gepeng. Tiga ubin dengan lebar 960 setinggi 540 + 720 + 540 = 1800 px.
#
# Pratinjau hanya menampilkan; tidak ada frame yang disimpan (ADR-14). Tekan Ctrl+C
# untuk berhenti; -e mengirim EOS agar Argus menutup sesi kamera dengan bersih.
set -euo pipefail

KAMERA="imx477,imx219,c920"
LEBAR=960
IMX477_ID=0
IMX219_ID=1
C920=""
DETIK=0
SINK="xvimagesink"

while [ $# -gt 0 ]; do
  case "$1" in
    --kamera) KAMERA="$2"; shift 2 ;;
    --lebar) LEBAR="$2"; shift 2 ;;
    --imx477-id) IMX477_ID="$2"; shift 2 ;;
    --imx219-id) IMX219_ID="$2"; shift 2 ;;
    --c920) C920="$2"; shift 2 ;;
    --detik) DETIK="$2"; shift 2 ;;
    --sink) SINK="$2"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "Argumen tidak dikenal: $1" >&2; exit 2 ;;
  esac
done

[[ "$LEBAR" =~ ^[0-9]+$ ]] && [ $((LEBAR % 8)) -eq 0 ] || { echo "--lebar harus kelipatan 8" >&2; exit 2; }
command -v gst-launch-1.0 >/dev/null || { echo "gst-launch-1.0 tidak ada" >&2; exit 2; }
if [ "$SINK" = "xvimagesink" ] && [ "${XDG_SESSION_TYPE:-x11}" = "wayland" ]; then
  echo "Sesi Wayland: xvimagesink tidak tersedia, memakai autovideosink." >&2
  SINK="autovideosink"
fi
if pgrep -x gst-launch-1.0 >/dev/null; then
  echo "Masih ada gst-launch-1.0 lain yang berjalan; hentikan dulu (pkill -INT gst-launch-1.0)." >&2
  exit 2
fi

cari_c920() {
  v4l2-ctl --list-devices 2>/dev/null | awk '/C920/ {f=1; next} f && /\/dev\/video/ {print $1; exit}'
}

tinggi() { echo $(( LEBAR * $1 / $2 / 2 * 2 )); }  # genap, untuk I420

TOPIK_Y=0
ELEMEN=()  # token pipa; setiap token satu argumen, jadi tidak ada eval
i=0
cabang() {  # cabang <sumber...> -- <label>; menambah konversi, label, dan antrean ke ubin i
  local h="$1"; shift
  local label="$1"; shift
  ELEMEN+=("$@" '!' video/x-raw,width="$LEBAR",height="$h",format=I420 '!'
    textoverlay "text=\"$label\"" valignment=top halignment=left "font-desc=\"Sans, 16\"" shaded-background=true
    '!' queue '!' "comp.sink_$i")
  TATA+=("sink_$i::xpos=0" "sink_$i::ypos=$TOPIK_Y")
  TOPIK_Y=$((TOPIK_Y + h))
  i=$((i + 1))
}
TATA=()
IFS=',' read -r -a DAFTAR <<<"$KAMERA"
for k in "${DAFTAR[@]}"; do
  case "$k" in
    imx477)
      cabang "$(tinggi 9 16)" "IMX477 sensor-id $IMX477_ID" \
        nvarguscamerasrc sensor-id="$IMX477_ID" '!' \
        'video/x-raw(memory:NVMM),width=1920,height=1080,framerate=30/1,format=NV12' '!' nvvidconv
      ;;
    imx219)
      cabang "$(tinggi 3 4)" "IMX219 sensor-id $IMX219_ID" \
        nvarguscamerasrc sensor-id="$IMX219_ID" '!' \
        'video/x-raw(memory:NVMM),width=1640,height=1232,framerate=30/1,format=NV12' '!' nvvidconv
      ;;
    c920)
      dev="${C920:-$(cari_c920)}"
      [ -n "$dev" ] && [ -e "$dev" ] || { echo "C920 tidak ditemukan; beri --c920 /dev/videoN" >&2; exit 2; }
      cabang "$(tinggi 9 16)" "C920 $dev" \
        v4l2src device="$dev" '!' image/jpeg,width=1280,height=720,framerate=30/1 '!' \
        jpegdec '!' videoconvert '!' videoscale
      ;;
    *) echo "Kamera tidak dikenal: $k (pilihan: imx477, imx219, c920)" >&2; exit 2 ;;
  esac
done

PIPA=(compositor name=comp background=black "${TATA[@]}" '!' queue '!' videoconvert '!' "$SINK" sync=false "${ELEMEN[@]}")

echo "Tinggi total: $TOPIK_Y px. Pipa:"
echo "gst-launch-1.0 -e ${PIPA[*]}"
if [ "$DETIK" -gt 0 ]; then
  timeout -s INT "$DETIK" gst-launch-1.0 -e "${PIPA[@]}" || true
else
  gst-launch-1.0 -e "${PIPA[@]}"
fi
