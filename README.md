<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/banner-dark.png">
  <img alt="Software-Architecture: pemrosesan sinyal dan model MoodIn, Proposal Tugas Akhir (Pra-TA)." src=".github/readme/banner-light.png" width="100%">
</picture>

<p align="center">
  <a href="#1-ruang-lingkup-tahap-pra-ta">Ruang lingkup</a> ·
  <a href="#2-struktur-repo">Struktur</a> ·
  <a href="#3-menjalankan">Menjalankan</a> ·
  <a href="#4-dataset">Dataset</a> ·
  <a href="#5-asal-kode">Asal kode</a> ·
  <a href="#6-rujukan">Rujukan</a>
</p>

Repositori ini berisi "otak" MoodIn: kode yang mengubah video wajah menjadi dua perkiraan, yaitu **tingkat stres** dan **kategori suasana hati** (_mood_). Tingkat stres diperkirakan dari sinyal denyut yang diekstraksi dari video wajah (_remote photoplethysmography_, rPPG) dan variabilitas denyut jantung (HRV). Kategori _mood_ diperkirakan dari gerak _landmark_ wajah. Inferensi berjalan lokal di NVIDIA Jetson Orin Nano Super. Uji pendahuluan dan pelatihan dengan dataset publik dijalankan di laptop penulis; dataset berlisensi dan data partisipan penelitian tidak diunggah ke layanan cloud (ADR-14 dan protokol yang disetujui Komite Etik Penelitian (KEP) ITS).

Repositori ini bagian dari proyek [MoodIn](https://github.com/MoodInBME/MoodIn-master), yang saat ini dikembangkan sebagai Proposal Tugas Akhir (Pra-TA). Kode antarmuka ada di [Interface-App](https://github.com/MoodInBME/Interface-App), dan skrip perangkat keras ada di [Hardware-Connections](https://github.com/MoodInBME/Hardware-Connections).

<p>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white">
  <img alt="Tahap Pra-TA" src="https://img.shields.io/badge/tahap-Pra--TA%20%28proposal%29-FF9898?style=flat-square">
  <img alt="Milestone aktif M1" src="https://img.shields.io/badge/milestone-M1-48C2FF?style=flat-square">
</p>

> [!NOTE]
> **Status (7 Des 2026):** kode tahap Pra-TA sudah menggantikan sebagian besar kode era GEMASTIK (tag [`gemastik-xix-2026`](https://github.com/MoodInBME/Software-Architecture/tree/gemastik-xix-2026)). Yang sudah ada: pemuat dataset publik, uji pendahuluan V1 sampai V7 di `scripts/validasi/`, layanan uji pendahuluan di `layanan/` yang berkomunikasi lewat MQTT, dan perkakas Jetson. Klasifikasi tingkat stres belum dilatih. Rincian metode ada di dokumen Proposal Tugas Akhir dan belum dipublikasikan.

## 1. Ruang lingkup tahap Pra-TA

MoodIn memakai dua jalur pemrosesan yang berjalan berdampingan. Keduanya membaca video wajah yang sama, tetapi menghasilkan keluaran yang berbeda.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src=".github/readme/ikon/jalur-fisiologis.png" width="40" alt=""><br>
      <b>Jalur fisiologis → tingkat stres</b><br>
      Sinyal denyut diestimasi dari perubahan warna kulit wajah yang sangat halus (rPPG), lalu diturunkan menjadi denyut jantung dan fitur HRV untuk klasifikasi tingkat stres. Jalur ini dikerjakan lebih dulu (M1).
    </td>
    <td width="50%" valign="top">
      <img src=".github/readme/ikon/jalur-wajah.png" width="40" alt=""><br>
      <b>Jalur wajah → kategori <i>mood</i></b><br>
      Gerak <i>landmark</i> wajah dianalisis untuk memperkirakan salah satu dari lima kategori: Ceria, Rileks, Netral, Cemas, atau Tertekan. Rancangannya menunggu keputusan bimbingan (M4).<br>
      <img src=".github/readme/mood/mood-ceria.png" width="26" alt="Ceria">
      <img src=".github/readme/mood/mood-rileks.png" width="26" alt="Rileks">
      <img src=".github/readme/mood/mood-netral.png" width="26" alt="Netral">
      <img src=".github/readme/mood/mood-cemas.png" width="26" alt="Cemas">
      <img src=".github/readme/mood/mood-tertekan.png" width="26" alt="Tertekan">
    </td>
  </tr>
</table>

| Bagian       | Keluaran                         | Kode yang ada sekarang                                                                      | Status 7 Des 2026                                                     |
| ------------ | -------------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Fisiologis   | Tingkat stres                    | `models/stc_rppg/`, `models/stress/`, `data/preprocessing/chrom.py`, pemuat UBFC-rPPG dan UBFC-Phys | Sinyal denyut dan fitur HRV diuji pada dataset publik; klasifikasi belum dilatih |
| Wajah        | Kategori _mood_                  | `models/st_gcn_graph_tran/`, `data/preprocessing/`, `data/loaders/`                         | Diuji pada AFEW-VA (valensi-_arousal_) dan DISFA (intensitas AU)      |
| Layanan      | Pesan MQTT ke antarmuka          | `layanan/` (inferensi, gestur, suara, cuaca), `communication/` (kontrak 2.1.0)              | Berjalan di laptop dan Jetson; mode nyata hanya untuk uji pendahuluan |
| Interaksi    | Peristiwa gestur tangan          | `interaction/`                                                                              | Berjalan di laptop; di Jetson menunggu uji ulang (lihat runbook)      |
| Fusi         | -                                | `models/fusion/` (era GEMASTIK)                                                             | Tidak dipakai; menunggu keputusan bimbingan                           |

## 2. Struktur repo

```text
Software-Architecture/
├── models/
│   ├── stc_rppg/              jalur fisiologis: STC-rPPG (model, loss, pelatihan, pascaproses)
│   ├── stress/                turunan HRV dan konfigurasi window
│   ├── st_gcn_graph_tran/     jalur wajah: ST-GCN dengan kepala valensi-arousal dan intensitas AU
│   └── fusion/                fusi era GEMASTIK (tidak dipakai)
├── data/
│   ├── loaders/               pemuat dataset (UBFC-rPPG, UBFC-Phys, AFEW-VA, DISFA, 300-W)
│   ├── preprocessing/         normalisasi landmark, window, CHROM, ROI pipi
│   └── dataset_cards/         kartu dataset: sumber, lisensi, cara pakai
├── layanan/                   proses uji pendahuluan: inferensi, gestur, suara, cuaca (MQTT)
├── interaction/               fitur gestur tangan dan mesin keadaan
├── communication/             klien MQTT dan skema pesan (kontrak 2.1.0, usulan 2.2.0)
├── evaluation/                metrik (CCC, ICC, NME)
├── scripts/
│   ├── validasi/              uji pendahuluan V1 sampai V7 (keluaran di luar repo)
│   ├── bench_jetson.py, cek_jetson.sh, pratinjau_kamera.sh, banding_trtexec.py   perkakas Jetson
│   └── e2e_putar_ulang.py     uji ujung ke ujung lewat mosquitto
├── requirements/              daftar paket per lingkungan (lingkungan beku di docs/lingkungan/)
├── config/                    konfigurasi inferensi dan contoh jalur data lokal
├── tests/                     uji pytest (tanpa data peserta atau dataset)
├── inference.py, train.py     jalur era GEMASTIK, dipertahankan sebagai arsip
└── JETSON_SETUP.md            panduan inference.py era GEMASTIK (arsip; lihat runbook Jetson)
```

## 3. Menjalankan

### Lingkungan

| Lingkungan | Python | Akselerator | Paket utama | Berkas |
| --- | --- | --- | --- | --- |
| Laptop Windows 11 (`.venv-gpu`) | 3.12.7 | RTX 4050 Laptop, CUDA 12.4 dari wheel torch, cuDNN 9.1 | torch 2.5.1+cu124, OpenCV 4.10.0 (contrib), dlib-bin 20.0.1, ONNX Runtime 1.18.1 (CPU) | [docs/setup-windows.md](docs/setup-windows.md), [docs/lingkungan/beku_laptop-venv-gpu.txt](docs/lingkungan/beku_laptop-venv-gpu.txt) |
| Jetson Orin Nano Super (`~/venv-moodin`) | 3.12.3 | L4T R39.2.2, CUDA 13.3, TensorRT 11.4 (`/usr/bin/trtexec`) | OpenCV 4.6.0 dan NumPy 1.26.4 dari apt, ONNX Runtime 1.32.0 (CPU), dlib 20.0.1, tanpa torch | [requirements/jetson-layanan.txt](requirements/jetson-layanan.txt), [docs/lingkungan/beku_jetson-venv-moodin.txt](docs/lingkungan/beku_jetson-venv-moodin.txt) |

Di Jetson, venv dibuat dengan `--system-site-packages` agar OpenCV apt (dengan GStreamer) terpakai. Jangan memasang `opencv-python` atau variannya, NumPy 2, torch dari PyPI, atau mediapipe tanpa `--no-deps` di venv Jetson; daftar lengkap ada di `requirements/jetson-layanan.txt`. Langkah pemasangan dan penanganan masalah ada di [runbook Jetson](https://github.com/MoodInBME/Hardware-Connections/blob/main/docs/runbook-jetson.md).

### Uji

```bash
python -m pytest tests -q
```

Uji tidak memerlukan dataset, kamera, atau broker; uji yang memerlukan mosquitto dilewati bila mosquitto tidak terpasang.

### Layanan uji pendahuluan

```bash
python -m layanan.inferensi --mode sim                 # tanpa kamera, data sintetis berlencana simulasi
python -m layanan.inferensi --mode nyata --kamera webcam:0 \
  --stgcn-onnx <berkas.onnx> --dlib-model <shape_predictor_68.dat> --yunet-model <yunet.onnx>
python -m layanan.gestur --kamera csi:1                # Jetson, IMX219
python scripts/e2e_putar_ulang.py                      # uji ujung ke ujung dengan mosquitto sementara
```

Model ONNX dan berkas dlib atau YuNet tidak disimpan di repo. Tidak ada frame kamera yang disimpan (ADR-14).

### Perkakas Jetson

| Skrip | Tujuan | Masukan | Keluaran |
| --- | --- | --- | --- |
| `scripts/cek_jetson.sh [python]` | Laporan keadaan sistem, kamera, layar, broker, dan paket; baris `MASALAH:` untuk paket yang menutupi apt | sistem Jetson | `~/moodin_runs/jetson/cek_jetson_<waktu>.txt` |
| `scripts/pratinjau_kamera.sh` | Pratinjau IMX477, IMX219, C920 disusun vertikal untuk layar potret | kamera | jendela pratinjau, tanpa berkas |
| `python scripts/bench_jetson.py` | ms per tahap (deteksi, landmark, ST-GCN, STC-rPPG, CHROM), persen frame berwajah, tegrastats | kamera C920 atau `--sumber sintetis`, model ONNX | `bench_jetson_<waktu>.json` |
| `python -m scripts.banding_trtexec` | Selisih keluaran engine TensorRT FP16 terhadap FP32 dan ONNX Runtime | ekspor JSON `trtexec --exportOutput` | JSON ringkasan |

Uji pendahuluan dengan dataset ada di [scripts/validasi/README.md](scripts/validasi/README.md).

## 4. Dataset

<img src=".github/readme/ikon/dataset.png" width="40" align="right" alt="">

Model dilatih dan diuji dengan dataset publik lebih dulu, sebelum ada data primer. Setiap dataset punya kartu yang menjelaskan sumber, lisensi, dan cara pakainya.

| Dataset   | Peran                                         | Status                                  | Kartu                                           |
| --------- | --------------------------------------------- | --------------------------------------- | ----------------------------------------------- |
| UBFC-Phys | Jalur fisiologis: HRV saat tugas stres        | Tersedia lokal                          | [ubfc-phys.md](data/dataset_cards/ubfc-phys.md) |
| UBFC-rPPG | Jalur fisiologis: estimasi denyut             | Tersedia lokal                          | [ubfc-rppg.md](data/dataset_cards/ubfc-rppg.md) |
| PURE      | Jalur fisiologis, pembanding lintas dataset   | Perlu permintaan akses                  | [pure.md](data/dataset_cards/pure.md)           |
| AFEW-VA   | Jalur wajah: valensi-_arousal_                | Tersedia lokal                          | [afew-va.md](data/dataset_cards/afew-va.md)     |
| DISFA     | Jalur wajah: intensitas AU                    | Diterima dengan lisensi akademik, lokal | [disfa.md](data/dataset_cards/disfa.md)         |
| 300-W     | Pemilihan detektor dan landmark wajah         | Tersedia lokal                          | -                                               |
| Aff-Wild2 | Jalur wajah, pembanding lintas dataset        | EULA diajukan                           | -                                               |

Semua dataset di atas hanya diproses di laptop penulis; tidak diunggah ke cloud dan tidak di-commit.

Data primer dari partisipan penelitian baru diambil setelah persetujuan etik dari KEP ITS terbit dan tidak pernah disimpan di repo ini; aturannya ada di [etika dan data](https://github.com/MoodInBME/MoodIn-master/blob/main/docs/etika-dan-data.md) (ADR-14). Berkas dataset, turunannya, dan citra wajah **tidak boleh** di-commit; pola pengecualiannya ada di `.gitignore`.

## 5. Asal kode

Repo ini dimulai pada era GEMASTIK XIX 2026 oleh tim VisionaryX. Tabel berikut merangkum penulis baris kode per berkas pada tag `gemastik-xix-2026`, berdasarkan `git blame` dan dibulatkan. Riwayat lengkap ada di `git log`.

| Berkas atau folder                                                                                                   | Penulis baris (kurang lebih)                   | Rujukan metode             |
| -------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | -------------------------- |
| `models/stc_rppg/`: `cdc.py`, `fsfe.py`, `stfe.py`, `predictor.py`, `loss.py`, `train.py`, `config.yaml`            | Tanuhita Setya Dhanurendra 100%                | STC-rPPG [1]               |
| `models/stc_rppg/ditac.py` (ditulis ulang mengikuti persamaan DiTAC di paper; versi awal karya Tanuhita)              | Jeremia 100%                                   | STC-rPPG [1]               |
| `models/stc_rppg/model.py`                                                                                           | Jeremia 58%, Tanuhita 41%                      | STC-rPPG [1]               |
| `models/stc_rppg/postprocessing.py`                                                                                  | Jeremia 100%                                   | —                          |
| `data/loaders/dataset_ubfc_loader.py`, `data/loaders/prepare_data_ubfc.py`                                           | Tanuhita sekitar 67%, Jeremia sekitar 33%      | UBFC-rPPG [4]              |
| `data/loaders/download_ubfc_kaggle.py`                                                                               | Jeremia 54%, Tanuhita 45%                      | —                          |
| `tests/test_stcrppg_shape.py`, `tests/test_ditac.py` (ditulis ulang dari `tests/main.py` dan `tests/test_ditac.py` versi awal karya Tanuhita) | Jeremia 100%                                   | —                          |
| `train.py`                                                                                                           | Jeremia 83%, Tanuhita 16%                      | —                          |
| `inference.py`                                                                                                       | Jeremia 99%; versi awal berkas dibuat Tanuhita | —                          |
| `models/st_gcn_graph_tran/`                                                                                          | Jeremia 100%                                   | ST-GCN [5], Graph-Tran [6] |
| `models/fusion/`, `data/preprocessing/`, `evaluation/`, `communication/`, `config/`, notebook, skrip Jetson, dokumen | Jeremia 100%                                   | —                          |

Nozomi Crystalle Padilla Malle dan Sitti Nurhalimah tidak menulis kode di repo ini. Isi yang dipindah saat reorganisasi folder pada Juli 2026 tetap tercatat atas nama penulis aslinya. Berkas kecil seperti `__init__.py` tidak dicantumkan.

## 6. Rujukan

1. L. Lin dkk., "STC-rPPG: A remote heart rate estimation network based on spatiotemporal–channel feature collaborative learning," _IEEE Transactions on Instrumentation and Measurement_, vol. 74, art. 4017910, 2025, doi: [10.1109/TIM.2025.3613915](https://doi.org/10.1109/TIM.2025.3613915).
2. R. Meziati Sabour, Y. Benezeth, P. De Oliveira, J. Chappé, dan F. Yang, "UBFC-Phys: A multimodal database for psychophysiological studies of social stress," _IEEE Transactions on Affective Computing_, vol. 14, no. 1, hal. 622–636, 2023, doi: [10.1109/TAFFC.2021.3056960](https://doi.org/10.1109/TAFFC.2021.3056960).
3. R. Stricker, S. Müller, dan H.-M. Gross, "Non-contact video-based pulse rate measurement on a mobile service robot," dalam _Proc. 23rd IEEE International Symposium on Robot and Human Interactive Communication (RO-MAN)_, 2014, hal. 1056–1062, doi: [10.1109/ROMAN.2014.6926392](https://doi.org/10.1109/ROMAN.2014.6926392).
4. S. Bobbia dkk., "Unsupervised skin tissue segmentation for remote photoplethysmography," _Pattern Recognition Letters_, 2019.
5. S. Yan, Y. Xiong, dan D. Lin, "Spatial temporal graph convolutional networks for skeleton-based action recognition," dalam _Proc. AAAI Conference on Artificial Intelligence_, 2018, doi: [10.1609/aaai.v32i1.12328](https://doi.org/10.1609/aaai.v32i1.12328).
6. R. Zhao, T. Liu, Z. Huang, D. P. K. Lun, dan K.-M. Lam, "Spatial-temporal graphs plus transformers for geometry-guided facial expression recognition," _IEEE Transactions on Affective Computing_, vol. 14, no. 4, hal. 2751–2767, 2023, doi: [10.1109/TAFFC.2022.3181736](https://doi.org/10.1109/TAFFC.2022.3181736).

Rujukan [2] dan [3] dipakai di kartu dataset.

## Lisensi

Belum ditetapkan; menunggu keputusan bersama calon dosen pembimbing. Tanpa berkas `LICENSE`, kode di repo ini tidak dilisensikan untuk dipakai ulang. Lisensi yang nanti dipilih hanya mencakup kode dan dokumen, bukan dataset maupun data partisipan.

---

<div align="center">
<sub>
Departemen Teknik Biomedik · Fakultas Teknologi Elektro dan Informatika Cerdas (FTEIC)<br>
Institut Teknologi Sepuluh Nopember · Surabaya, Indonesia
</sub>
<br><br>
<sub>Ikon antarmuka: <a href="https://tabler.io/icons">Tabler Icons</a> (MIT), lihat <a href=".github/readme/KREDIT.md">kredit aset</a>. Ikon suasana hati: desain tim MoodIn.</sub>
</div>
