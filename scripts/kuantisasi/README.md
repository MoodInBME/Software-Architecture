# Template kuantisasi (laptop ke Jetson)

Alur baku untuk membawa model PyTorch ke Jetson Orin Nano (TensorRT 11.4, CUDA 13). Alur ini mengikuti log Jetson 7 Des 2026 dan dibakukan supaya setiap model (ST-GCN, STC-rPPG) melewati langkah yang sama.

```
 laptop                               laptop atau Jetson          Jetson
┌────────────────────┐   ┌───────────────────────────┐   ┌─────────────────────────────┐
│ 1. ekspor_onnx.py  │──▶│ 2. onnx_fp16.py           │──▶│ 3. bangun_engine.sh         │
│ checkpoint .pt     │   │ FP32 ke FP16              │   │ trtexec, batch 1,           │
│ ke ONNX FP32       │   │ keep_io_types             │   │ strongly typed, tanpa --fp16│
│ batch 1, opset 17  │   │ node DiTAC tetap FP32     │   │ engine FP32 dan FP16        │
└────────────────────┘   └───────────────────────────┘   └──────────────┬──────────────┘
                                                                         │ keluaran_NNN.json
┌──────────────────────────────────────────────────────┐                 │
│ 4. banding_keluaran.py                               │◀────────────────┘
│ 100 masukan sintetis, acuan ONNX Runtime FP32        │
│ selisih maks, selisih mean, delta CCC (ST-GCN),      │
│ delta HR bpm (STC-rPPG); JSON sesuai skema_hasil.json│
└──────────────────────────────────────────────────────┘
```

## Langkah

1. **Ekspor** (laptop, butuh torch):

   ```
   python -m scripts.kuantisasi.ekspor_onnx --model stcrppg --bobot <checkpoint.pt> --keluaran <folder>
   ```

   Tanpa `--bobot` model berbobot acak. Hasilnya hanya untuk uji waktu, bukan akurasi. JSON pendamping mencatat `bobot_terlatih` dan SHA-256.

2. **FP16** (onnx dan onnxconverter-common):

   ```
   python -m scripts.kuantisasi.onnx_fp16 --masukan stcrppg_fp32.onnx --keluaran stcrppg_fp16.onnx --pola-node /ditac/
   python -m scripts.kuantisasi.onnx_fp16 --masukan stgcn_fp32.onnx --keluaran stgcn_fp16.onnx
   ```

   Masukan dan keluaran tetap float32. Node DiTAC (STC-rPPG) dibiarkan FP32, karena di FP16 build TensorRT gagal pada node Sub (Half vs Float) dan CumSum mengakumulasi error. Daftar node FP32 ditulis ke `<keluaran>.fp32_nodes.json`.

3. **Engine** (Jetson):

   ```
   bash scripts/kuantisasi/bangun_engine.sh stcrppg_fp16.onnx stcrppg_fp16.engine masukan_stcrppg keluaran_stcrppg_fp16
   ```

   TensorRT 11 strongly typed: presisi mengikuti tipe di ONNX, jadi engine FP16 dibangun dari ONNX FP16. Skrip tidak pernah memberi `--fp16`; `--stronglyTyped` dipakai hanya bila `trtexec --help` mencantumkannya. Batch 1. Info lapisan disimpan ke `<engine>.layers.json`.

4. **Banding** (Jetson atau laptop):

   ```
   python -m scripts.kuantisasi.banding_keluaran buat --model stcrppg --keluaran masukan_stcrppg
   python -m scripts.kuantisasi.banding_keluaran banding --model stcrppg --onnx-fp32 stcrppg_fp32.onnx \
       --masukan masukan_stcrppg --trt keluaran_stcrppg_fp16 --engine stcrppg_fp16.engine \
       --presisi fp16_trt --keluaran banding_stcrppg_fp16.json
   ```

   Masukan sintetis (bukan data peserta). Satu klip STC-rPPG 25 MB, jadi 100 klip sekitar 2,5 GB disk. `delta_ccc` adalah kesetiaan terhadap FP32, bukan akurasi terhadap label. Akurasi terhadap label tetap dari V6 (window penuh AFEW-VA).

## INT8

Kuantisasi INT8 dinamis (`onnxruntime.quantization.quantize_dynamic`, lihat `scripts/validasi/v6_kuantisasi.py`) hanya dipakai di ONNX Runtime CPU. Alasannya:

- Graf INT8 dinamis memakai `DynamicQuantizeLinear`, `ConvInteger`, dan `MatMulInteger` (ISU-162). Skala aktivasi dihitung saat jalan. TensorRT tidak membangun `ConvInteger`; TensorRT butuh graf QDQ statis (`QuantizeLinear`/`DequantizeLinear`) dengan skala dari kalibrasi.
- INT8 TensorRT berarti kalibrasi dengan data representatif. Untuk STC-rPPG itu potongan wajah, yang tidak boleh keluar dari perangkat lokal (ADR-14), dan untuk model sekecil ini FP16 sudah memenuhi target waktu (ST-GCN 2,6 ms, log Jetson 7 Des).
- Di ONNX Runtime CPU laptop, INT8 dinamis ST-GCN tidak lebih cepat dari FP32 (24,7 vs 24,1 ms, V6 sesi 18), jadi INT8 hanya dilaporkan sebagai pembanding ukuran berkas.

## Tes

`tests/test_kuantisasi.py`: FP16 dengan node block list pada graf kecil, banding dan skema, dan `bash -n` pada `bangun_engine.sh` (tanpa `--fp16`).
