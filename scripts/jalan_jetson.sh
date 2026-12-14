#!/usr/bin/env bash
# Jalankan semua layanan MoodIn di Jetson dengan setelan Jetson, lalu aplikasi Flutter.
# Laptop tidak memakai skrip ini; bawaan setiap layanan tetap mode simulasi.
#
#   bash scripts/jalan_jetson.sh            # mode nyata, semua layanan
#   MOODIN_MODE_DOKUMENTASI=1 bash scripts/jalan_jetson.sh --dokumentasi
#
# Variabel yang bisa diubah (nilai bawaan di bawah):
#   MOODIN_KAMERA_WAJAH   webcam:0   C920 (cek indeks dengan: v4l2-ctl --list-devices)
#   MOODIN_GESTUR_KAMERA  csi:0      IMX219-120
#   MOODIN_GESTUR_AREA    ~/moodin_data/area_gestur.json   ROI hasil --kalibrasi-area (bila ada)
#   MOODIN_STGCN_ONNX, MOODIN_DLIB_MODEL, MOODIN_YUNET_MODEL   jalur model di ~/models
#   TOMORROW_API_KEY, MOODIN_LOKASI   cuaca nyata bila kunci ada, selain itu simulasi
#   GOOGLE_APPLICATION_CREDENTIALS    suara Google bila berkas ada, selain itu simulasi
#   MOODIN_APP            ~/MoodIn/Interface-App/build/linux/arm64/release/bundle/moodin_cermin
# Kunci API hanya dibaca dari lingkungan, tidak pernah dicetak.
# Semua proses latar dihentikan saat skrip berakhir (Ctrl+C) lewat trap.
set -euo pipefail

if [ -z "${VIRTUAL_ENV:-}" ]; then
    echo "Aktifkan venv dulu: source ~/venv-moodin/bin/activate" >&2
    exit 1
fi
AKAR=$(cd "$(dirname "$0")/.." && pwd)
cd "$AKAR"
DOK=()
if [ "${1:-}" = "--dokumentasi" ]; then
    if [ "${MOODIN_MODE_DOKUMENTASI:-}" != "1" ]; then
        echo "--dokumentasi butuh MOODIN_MODE_DOKUMENTASI=1 (adendum ADR-14)" >&2
        exit 2
    fi
    DOK=(--mode-dokumentasi)
    echo "MODE DOKUMENTASI: pratinjau berlandmark tampil, frame tidak disimpan."
fi

M=${MOODIN_MODELS:-$HOME/models}
export MOODIN_STGCN_ONNX=${MOODIN_STGCN_ONNX:-$M/stgcn_fp32.onnx}
export MOODIN_DLIB_MODEL=${MOODIN_DLIB_MODEL:-$M/shape_predictor_68_face_landmarks.dat}
export MOODIN_YUNET_MODEL=${MOODIN_YUNET_MODEL:-$M/face_detection_yunet_2026may.onnx}
export MOODIN_GESTUR_KAMERA=${MOODIN_GESTUR_KAMERA:-csi:0}
export MOODIN_GESTUR_AREA=${MOODIN_GESTUR_AREA:-$HOME/moodin_data/area_gestur.json}
KAMERA_WAJAH=${MOODIN_KAMERA_WAJAH:-webcam:0}
APP=${MOODIN_APP:-$HOME/MoodIn/Interface-App/build/linux/arm64/release/bundle/moodin_cermin}

python3 scripts/cek_model.py "$MOODIN_YUNET_MODEL" "$MOODIN_DLIB_MODEL"

if ! pgrep -x mosquitto >/dev/null; then
    echo "mosquitto belum berjalan: sudo systemctl start mosquitto" >&2
    exit 1
fi

if [ -n "${TOMORROW_API_KEY:-}" ]; then CUACA=tomorrow; else CUACA=simulasi; fi
if [ -n "${GOOGLE_APPLICATION_CREDENTIALS:-}" ] && [ -f "$GOOGLE_APPLICATION_CREDENTIALS" ]; then
    SUARA=google
else
    SUARA=simulasi
fi
echo "cuaca: $CUACA, suara: $SUARA, kamera wajah: $KAMERA_WAJAH, gestur: $MOODIN_GESTUR_KAMERA"

PIDS=()
LOG=${MOODIN_LOG:-$HOME/moodin_runs/layanan}
mkdir -p "$LOG"
hentikan() {
    for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null || true; done
    wait 2>/dev/null || true
    echo "semua layanan dihentikan"
}
trap hentikan EXIT INT TERM

python3 -m layanan.cuaca --mode "$CUACA" >"$LOG/cuaca.log" 2>&1 &
PIDS+=($!)
python3 -m layanan.suara --mode "$SUARA" >"$LOG/suara.log" 2>&1 &
PIDS+=($!)
python3 -m layanan.gestur "${DOK[@]}" >"$LOG/gestur.log" 2>&1 &
PIDS+=($!)
python3 -m layanan.inferensi --mode nyata --kamera "$KAMERA_WAJAH" "${DOK[@]}" >"$LOG/inferensi.log" 2>&1 &
PIDS+=($!)

if [ -x "$APP" ]; then
    "$APP"
else
    echo "Aplikasi Flutter tidak ditemukan di $APP; layanan tetap berjalan (Ctrl+C untuk berhenti)." >&2
    wait
fi
