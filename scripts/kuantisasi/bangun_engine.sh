#!/usr/bin/env bash
# Langkah 3 (Jetson): bangun engine TensorRT dari ONNX, batch 1, lalu (opsional) jalankan
# engine pada berkas masukan dari banding_keluaran.py untuk langkah 4.
#
# TensorRT 11 bersifat strongly typed: presisi mengikuti tipe tensor di ONNX. Flag --fp16
# sudah dihapus dari trtexec, jadi engine FP16 dibangun dari ONNX FP16 (onnx_fp16.py),
# engine FP32 dari ONNX FP32. Skrip ini tidak pernah memberi --fp16.
#
# Pakai:
#   bash scripts/kuantisasi/bangun_engine.sh <onnx> <engine> [folder_masukan] [folder_keluaran]
# Contoh:
#   bash scripts/kuantisasi/bangun_engine.sh ~/moodin_runs/kuantisasi/stcrppg_fp16.onnx \
#       ~/moodin_runs/kuantisasi/stcrppg_fp16.engine \
#       ~/moodin_runs/kuantisasi/masukan_stcrppg ~/moodin_runs/kuantisasi/keluaran_stcrppg_fp16
#
# folder_masukan berisi masukan_000.bin ... dari "banding_keluaran.py buat". Bila diberikan,
# engine dijalankan sekali per berkas dan keluarannya ditulis ke folder_keluaran/keluaran_NNN.json.
set -euo pipefail

if [ "$#" -lt 2 ]; then
    sed -n '2,18p' "$0"
    exit 2
fi
ONNX=$1
ENGINE=$2
MASUKAN=${3:-}
KELUARAN=${4:-}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
if ! command -v "$TRTEXEC" >/dev/null 2>&1; then
    TRTEXEC=$(command -v trtexec || true)
fi
if [ -z "$TRTEXEC" ]; then
    echo "trtexec tidak ditemukan (set TRTEXEC=/jalur/trtexec)" >&2
    exit 1
fi
if [ ! -f "$ONNX" ]; then
    echo "ONNX tidak ada: $ONNX" >&2
    exit 1
fi

TIPE=()
if "$TRTEXEC" --help 2>&1 | grep -q -- '--stronglyTyped'; then
    TIPE=(--stronglyTyped)
fi

LOG="${ENGINE%.engine}.build.log"
echo "[bangun] $ONNX -> $ENGINE (batch 1, ${TIPE[*]:-tanpa flag tipe})"
"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" "${TIPE[@]}" \
    --memPoolSize=workspace:1024 --skipInference --profilingVerbosity=detailed \
    >"$LOG" 2>&1 || {
    echo "[bangun] gagal, lihat $LOG" >&2
    tail -n 20 "$LOG" >&2
    exit 1
}
"$TRTEXEC" --loadEngine="$ENGINE" --dumpLayerInfo --exportLayerInfo="${ENGINE%.engine}.layers.json" \
    --iterations=1 --warmUp=0 --duration=0 >/dev/null 2>&1 || true
echo "[bangun] selesai; info lapisan di ${ENGINE%.engine}.layers.json"

if [ -n "$MASUKAN" ]; then
    if [ -z "$KELUARAN" ]; then
        echo "folder_keluaran wajib bila folder_masukan diberikan" >&2
        exit 2
    fi
    mkdir -p "$KELUARAN"
    NAMA_MASUKAN=${NAMA_MASUKAN:-masukan}
    n=0
    for f in "$MASUKAN"/masukan_*.bin; do
        [ -e "$f" ] || continue
        idx=$(basename "$f" .bin)
        idx=${idx#masukan_}
        "$TRTEXEC" --loadEngine="$ENGINE" --loadInputs="${NAMA_MASUKAN}:$f" \
            --exportOutput="$KELUARAN/keluaran_${idx}.json" \
            --iterations=1 --warmUp=0 --duration=0 >/dev/null 2>&1
        n=$((n + 1))
    done
    echo "[jalan] $n masukan -> $KELUARAN"
    "$TRTEXEC" --loadEngine="$ENGINE" --iterations=200 --warmUp=500 \
        >"${ENGINE%.engine}.waktu.log" 2>&1 || true
    grep -E "GPU Compute Time|Throughput" "${ENGINE%.engine}.waktu.log" || true
fi
