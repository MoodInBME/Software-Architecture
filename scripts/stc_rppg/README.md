# STC-rPPG: data training dan ekspor

## 1. Potongan wajah UBFC-rPPG

```
python -m scripts.stc_rppg.siapkan_ubfc_rppg --akar <UBFC-rPPG/DATASET_2> \
    --keluaran <prepared/ubfc-rppg-stc> --dlib-model <shape_predictor_68_face_landmarks.dat> \
    --yunet-model <face_detection_yunet_2026may.onnx> --pekerja 4
```

Potongan dibuat dengan jalur yang sama dengan Jetson: YuNet 2026may lewat ONNX Runtime tiap 10 frame dengan pelacakan, 68 landmark dlib, kotak pembatas landmark tanpa margin, 128 x 128. Prepare lama (`data/loaders/prepare_data_ubfc.py`, Haar cascade dengan margin 15 persen) tidak dipakai lagi untuk training, karena ROI-nya berbeda dari ROI saat inferensi.

Hasil laptop 13 Des 2026: 42 subjek, 279 detik dengan 4 proses, proporsi frame berwajah 1,0 di semua subjek, video uint8 sekitar 93 MB per subjek. Berkas berisi citra wajah: hanya di disk lokal (EULA UBFC-rPPG, ADR-14).

## 2. Training

```
python -m models.stc_rppg.train --config <config lokal>
```

Config lokal berbeda dari `models/stc_rppg/config.yaml` di jalur data dan checkpoint, ditambah tiga penyesuaian untuk RTX 4050 6 GB:

| Kunci | Paper / config repo | Laptop sesi 19 | Alasan |
| --- | --- | --- | --- |
| `batch_size` | 2 | 1 | batch 2 melebihi VRAM 6 GB dan melambat karena memori bersama |
| `stride` | 64 | 128 | satu langkah 5,1 s; klip tanpa tumpang tindih memangkas waktu epoch separuh |
| `epochs` | 30 | 10 (dilanjutkan dengan `resume: auto`) | sekitar 1 jam per epoch |

Split subjek 8:2 seed 42 (`split_subjects`): 34 subjek training, 8 subjek test. `train.py` menyimpan `best_model.pt` menurut MAE HR pada subjek test. Angka itu bias optimistis karena test ikut memilih epoch, jadi yang dilaporkan adalah MAE epoch terakhir; `best_model.pt` dicatat sebagai pembanding.

## 3. Ekspor untuk Jetson

```
python -m scripts.kuantisasi.ekspor_onnx --model stcrppg --bobot <stc_ckpt/epoch_010.pt> --nama stcrppg_ubfc --keluaran <folder>
```

Lalu ikuti `scripts/kuantisasi/README.md` (FP16 dengan DiTAC FP32, engine TensorRT, banding 100 masukan).
