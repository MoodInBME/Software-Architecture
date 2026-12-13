# `scripts/validasi/` — validasi lokal

Semua skrip menulis keluaran ke luar repo (bawaan `D:/moodin_runs/`). Lokasi data dan keluaran dibaca dari `config/paths.local.yaml` (salin dari `config/paths.example.yaml`); argumen eksplisit tetap menang. `python -m scripts.manifest_data` mencatat jumlah berkas dan hash tiap dataset serta duplikat lintas folder. Peta blok diagram ke skrip ada di `docs/jejak-diagram.md`.

| Skrip | Isi |
| --- | --- |
| `v1_nme_300w.py` | NME 68 landmark pada 300-W: MediaPipe varian A/B, OpenFace (CSV FaceLandmarkImg), dlib HOG + shape_predictor_68, kotak YuNet + shape_predictor_68 |
| `v1_kalibrasi_yunet.py` | parameter pemetaan kotak YuNet ke gaya kotak HOG dlib, dipasang pada bagian training 300-W; dipakai V1 lewat `--kalibrasi` |
| `waktu_landmark.py` | waktu per frame pada video 640x480 untuk dlib HOG, YuNet + dlib, dan tracking antarframe; dijalankan di laptop dan Jetson |
| `v2_afew_stgcn.py` | ST-GCN head valence-arousal pada AFEW-VA, GroupKFold per aktor. `--arsitektur u2\|u4\|u6\|u9\|u4t` untuk ablasi, `--seed N`, `--kurva` (loss dan CCC per epoch), `--acuan-lipatan <manifest T90>` agar window T lain memakai aktor test yang sama per fold. Ringkasan mencatat persen window berpadding dan persen frame padding |
| `v3_chrom_ubfcphys.py` | CHROM terhadap BVP kontak UBFC-Phys, HR per window 60 detik |
| `v4_unduh_ubfcphys.py`, `v4_fitur_ubfcphys.py` | UBFC-Phys: berkas sinyal 56 subjek, pilih 10 test + 10 ctrl, video bertahap (CHROM lalu video dihapus), tabel fitur HRV window 60 dan 120 detik dengan baseline T1 awal |
| `v3b_chrom_ubfcrppg.py` | CHROM pada UBFC-rPPG DATASET_2, MAE dan RMSE HR per subjek terhadap PPG kontak |
| `profil_v4.py` | profil data dan gambar EDA ml-pipeline dari CSV fitur V4, satu folder per panjang window |
| `v5_ekspor_onnx.py`, `v5_jetson_trt.sh`, `v5_kalibrasi_int8.py` | ekspor ONNX dan TensorRT di Jetson (arsip; ekspor yang berlaku ada di V6) |
| `laporan_padding_afew.py` | jumlah window dan persen frame padding AFEW-VA dari panjang klip asli (tanpa resampling 30 Hz) |
| `v6_kuantisasi.py` | ekspor ST-GCN ONNX FP32, FP16 (bobot float16, masukan dan keluaran float32), INT8 dinamis; ms CPU, selisih keluaran, dan CCC terhadap FP32. `--hanya-penuh` mengevaluasi window tanpa padding saja; `--lipatan 0 1 2 3 4` menggabungkan prediksi test semua fold. STC-rPPG FP32 dan FP16 bobot acak |
| `v7_disfa_landmark.py` | DISFA: peta 66 titik bawaan ke 68 titik iBUG (`--indeks`), lalu ekstraksi ulang YuNet + dlib 68 titik pada video kiri 640 x 480; frame gagal dicatat dan tidak diisi |
| `v7_disfa_au.py` | DISFA: window 3 detik (t90 interpolasi trajektori 20 ke 30 Hz, t60 tanpa interpolasi), AU head di atas ST-GCN, 3 fold subjek; ICC(3,1) dan MAE per AU. Opsi perbaikan: `--norm-subjek`, `--bobot-nonnol`, `--seed` (training) terpisah dari `--seed-lipatan` (fold), `--sufiks` |
| `grafik_slide.py` | PNG 200 dpi untuk slide: kurva u4, ablasi 3 seed, DISFA t90/t60, T45 vs T90, DISFA sebelum dan sesudah perbaikan |

**Graf ONNX tanpa mask.** ONNX ST-GCN tidak punya masukan mask frame. Hasilnya hanya sah untuk window penuh (T frame asli tanpa padding), yaitu kondisi di cermin. Pada window berpadding, frame padding ikut di-average dan CCC turun. Pada 324 window penuh AFEW-VA T90 (5 fold), keluaran PyTorch dengan mask, PyTorch tanpa mask, dan ONNX FP32 sama persis (selisih maks 0).

## Menjalankan dan lingkungan

Semua perintah dijalankan dari root repo dengan `python -m scripts.validasi.<nama>` di `.venv-gpu` laptop (Python 3.12.7, torch 2.5.1+cu124, CUDA 12.4, OpenCV 4.10.0, dlib-bin 20.0.1, ONNX Runtime 1.18.1, onnx dan onnxconverter-common sesuai `requirements/ekspor-opsional.txt`; daftar lengkap `docs/lingkungan/beku_laptop-venv-gpu.txt`). Masukan dibaca dari folder dataset lokal (`config/paths.local.yaml`; DISFA bawaan `D:/DISFA`), keluaran ditulis ke `D:/moodin_runs/<uji>/`. Setiap JSON hasil memuat versi lingkungan dan commit git (`info_lingkungan`).

| Uji | Perintah contoh | Masukan | Keluaran utama |
| --- | --- | --- | --- |
| Prepare AFEW-VA | `python data/loaders/afew_va.py prepare --root D:/AFEW-VA --output_dir D:/moodin_runs/prepared/afew-va-T45 --landmarks gt --clip_len 45 --stride 15` | JSON anotasi AFEW-VA | `manifest.json`, `clips/*.pt` (di luar repo) |
| V2 ablasi | `python -m scripts.validasi.v2_afew_stgcn --T 90 --arsitektur u2 --seed 43 --kurva --keluaran D:/moodin_runs/ablasi_s17/seed43` | `prepared/afew-va-T90` | `v2_T90_<arsitektur>_ringkasan.json`, `kurva_T90_<arsitektur>.png` |
| V2 T45 | `python -m scripts.validasi.v2_afew_stgcn --T 45 --manifest D:/moodin_runs/prepared/afew-va-T45/manifest.json --acuan-lipatan D:/moodin_runs/prepared/afew-va-T90/manifest.json --arsitektur u2 --seed 42 --kurva --keluaran D:/moodin_runs/t45_s18/seed42` | `prepared/afew-va-T45` | `v2_T45_<arsitektur>_ringkasan.json` (dengan statistik padding) |
| V6 window penuh | `python -m scripts.validasi.v6_kuantisasi --keluaran D:/moodin_runs/v6_penuh --lipatan 0 1 2 3 4 --hanya-penuh --tanpa-stcrppg` | bobot `v2_b3/T90`, `prepared/afew-va-T90` | `v6_penuh/v6_kuantisasi_penuh.json`, berkas `.onnx` |
| V7 a dan b | `python -m scripts.validasi.v7_disfa_landmark --indeks`, lalu `python -m scripts.validasi.v7_disfa_landmark --proses 6` | video kiri dan landmark DISFA | `disfa/v7_indeks.json`, PNG indeks (lokal), `disfa/landmark68/SN###.npz`, `disfa/v7_ekstraksi.json` |
| V7 c dan d | `python -m scripts.validasi.v7_disfa_au --varian t90 t60` | `disfa/landmark68`, label AU DISFA | `disfa/v7_au_t90.json`, `disfa/v7_au_t60.json` |
| V7 perbaikan | `python -m scripts.validasi.v7_disfa_au --varian t90 --norm-subjek --bobot-nonnol --seed 43 --sufiks _perbaikan_s43` | sama | `disfa/v7_au_t90_perbaikan_s43.json` |
| Grafik slide | `python -m scripts.validasi.grafik_slide --runs D:/moodin_runs --keluaran D:/moodin_runs/grafik_slide` | JSON hasil di atas | `01` sampai `05` PNG, `grafik_slide.json` |

Training di GPU tidak sepenuhnya deterministik (ISU-137), sehingga angka yang dibandingkan antarkonfigurasi diulang minimal 3 seed sebelum dipakai di naskah. Istilah teknis di grafik dan tabel ditulis dalam bahasa aslinya (fold, window, mean, error, training, test), tidak diterjemahkan.

## Kandidat landmark pihak ketiga untuk V1

Tidak ada yang dipasang otomatis; semuanya opsional dan hanya untuk pembanding.

- **dlib di Windows.** PyPI tidak punya wheel `dlib` resmi untuk Windows (hanya kode sumber). Paket `dlib-bin` 20.0.1.post1 menyediakan wheel `cp312-win_amd64`; paket itu dibangun ulang oleh pihak ketiga ([alesanfra/dlib-wheels](https://github.com/alesanfra/dlib-wheels)), bukan oleh pengembang dlib. Lisensi dlib: Boost Software License. Alternatif tanpa biner pihak ketiga: memasang `dlib` dari kode sumber di WSL2 atau Jetson (butuh CMake dan kompiler C++).
- **Model `shape_predictor_68_face_landmarks.dat`** (dlib.net/files). Model ini dilatih dengan dataset iBUG 300-W. Menurut catatan pengembang dlib, lisensi dataset itu tidak mengizinkan pemakaian komersial, sehingga model ini hanya dipakai untuk riset dan perbandingan. Model tidak disimpan di repo.
- **YuNet**: sampai sesi 18 `face_detection_yunet_2023mar.onnx` lewat `cv2.FaceDetectorYN` (OpenCV 4.10). Sejak sesi 19 jalur bawaan `waktu_landmark.Jalur` (dipakai V7, bench Jetson, layanan inferensi, dan potongan STC-rPPG) adalah `face_detection_yunet_2026may.onnx` lewat ONNX Runtime (`data/preprocessing/yunet_ort.py`), karena OpenCV 4.6 di Jetson tidak bisa memuat 2023mar. Pada 441 gambar hasilnya sama dengan 2023mar lewat OpenCV 4.10 (selisih kotak maksimum 0,00015 px), jadi landmark DISFA dan V1 lama tetap sah. `v1_nme_300w.py` dan `v1_kalibrasi_yunet.py` masih memakai `cv2.FaceDetectorYN` dengan 2023mar untuk mengulang hasil lama. Sumber, SHA-256, dan lisensi (MIT) ada di `docs/sumber-model.md`. Model tidak disimpan di repo.
- **OpenFace 2.2.0** (FaceLandmarkImg): lisensi akademik nonkomersial; dijalankan terpisah dan hanya CSV keluarannya yang dibaca.

## Kalibrasi kotak YuNet (T1.2)

Kotak YuNet lebih tinggi dan lebih ke atas daripada kotak HOG dlib, padahal shape_predictor_68 dilatih dengan kotak HOG. `v1_kalibrasi_yunet.py` mencari geser pusat (`dx`, `dy`, relatif ukuran kotak) dan skala (`sw`, `sh`) sebagai median atas pasangan kotak YuNet dan HOG pada gambar yang sama.

- Data pemasangan: bagian training 300-W (lfpw/trainset, helen/trainset, afw). Folder `01_Indoor`, `02_Outdoor`, dan `testset` ditolak skrip supaya 600 gambar uji V1 tidak ikut dipakai.
- Urutan kerja: jalankan `v1_kalibrasi_yunet.py`, lalu V1 dengan `--kalibrasi <folder>/kalibrasi_yunet_dlib.json`. V1 lalu melaporkan `yunet_dlib` dan `yunet_dlib_kalibrasi` berdampingan.
- `waktu_landmark.py` menerima `--kalibrasi` yang sama, sehingga waktu dan akurasi diukur pada konfigurasi yang sama.

## Catatan keadilan V1

- Setiap kandidat memilih wajah yang kotaknya paling dekat dengan kotak anotasi `.pts`, lalu dihitung "cocok" bila IoU kotak landmark prediksi dan anotasi >= 0,3. NME mean dan median hanya dihitung pada gambar yang cocok; AUC dan persen gagal dihitung atas semua gambar.
- Topologi MediaPipe FaceMesh bukan iBUG-68. Titik rahang dan alis hasil subset tidak berimpit secara definisi dengan anotasi 300-W, sehingga NME wilayah rahang dan alis MediaPipe mencampur error deteksi dengan selisih definisi titik.
- dlib dan OpenFace dilatih dengan data training keluarga 300-W (anotasi dan konvensi 68 titik yang sama), sedangkan 600 gambar Indoor/Outdoor adalah set uji terpisah [Sedang, perlu dicek di makalah masing-masing]. Kesamaan konvensi anotasi menguntungkan keduanya dibanding MediaPipe.
