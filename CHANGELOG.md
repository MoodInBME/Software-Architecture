# Changelog — Software-Architecture

Perubahan penting pada repo ini dicatat di sini. Perubahan yang berdampak ke repo lain ditandai **[lintas repo]**.

Format mengikuti [Keep a Changelog](https://keepachangelog.com/id/1.1.0/).

## [Unreleased] — tahap Pra-TA

### Diubah

- `README.md` ditulis ulang untuk fase TA: ruang lingkup per jalur, cara menjalankan, tabel dataset, "Asal kode", dan rujukan.
- `data/dataset_cards/ubfc-rppg.md` diberi status pada fase TA.
- `data/dataset_cards/label-harmonization.md` dan `models/st_gcn_graph_tran/README.md` diberi catatan bahwa isinya versi era GEMASTIK.
- `README.md` ditata ulang (Fase B2): banner terang/gelap, kartu dua jalur pemrosesan, dan narasi yang lebih deskriptif. Istilah diselaraskan dengan tahap Proposal Tugas Akhir (Pra-TA); "kontrak versi TA" menjadi "kontrak pesan v2".
- `data/dataset_cards/ubfc-phys.md`, `ubfc-rppg.md`, `label-harmonization.md`, `models/st_gcn_graph_tran/README.md`, dan `docs/arsip-gemastik/README.md`: istilah "fase TA" diganti "tahap Pra-TA".
- Rujukan path di komentar `data/preprocessing/landmark_extraction_mediapipe.py` dan `models/st_gcn_graph_tran/labels.py`, serta pesan petunjuk di `train.py`, disesuaikan dengan lokasi arsip yang baru.
- `README.md` (Fase C1): pelatihan di Kaggle atau Colab dibatasi pada dataset publik; data primer diambil setelah persetujuan etik KEP ITS dan tidak disimpan di repo. Bagian Lisensi menegaskan bahwa lisensi tidak mencakup dataset dan data partisipan.
- `.gitignore` (Fase C1): bagian 9 untuk folder data partisipan dan rekaman uji. **[lintas repo]** Pola yang sama ditambahkan di semua repo aktif (ADR-14 di MoodIn-master).
- Pita denyut jantung jalur fisiologis menjadi 0,75–4,0 Hz (sebelumnya 0,7–3,5 Hz) agar sama dengan rancangan Pra-TA dan paper rujukan STC-rPPG. Filter pascaproses, rugi domain frekuensi, estimasi BPM di `inference.py`, dan `models/stc_rppg/train.py` kini membaca satu konstanta yang sama.
- `models/stc_rppg/config.yaml` tidak lagi memuat `loss.freq_low`, `loss.freq_high`, `postprocessing.lowcut`, dan `postprocessing.highcut`. Config yang masih memuat kunci itu ditolak `train.py` dengan pesan galat. Contoh perintah di docstring `train.py` disesuaikan dengan lokasi folder `models/`.
- Estimasi BPM disatukan di `rPPGProcessor.estimate_bpm()` (filter lalu puncak spektrum ber-_zero-padding_). `bpm_from_signal()` di `inference.py` dan evaluasi di `models/stc_rppg/train.py` memanggilnya, sehingga BPM di cermin tidak lagi terkuantisasi sekitar 14 bpm pada klip 128 frame.
- Rugi domain frekuensi STC-rPPG kini bawaan `mae_hr`: selisih mutlak HR prediksi dan HR acuan (bpm), dengan HR prediksi dari _soft-argmax_ spektrum agar dapat diturunkan. Rugi KL-PSD versi lama tetap tersedia lewat `loss.freq_loss: kl_psd` di `models/stc_rppg/config.yaml`. Konfigurasi rugi dibangun lewat `build_criterion()` di `train.py`.
- `models/stc_rppg/config.yaml`: `training.lr` AdaDelta menjadi 1,0 sesuai paper rujukan STC-rPPG (sebelumnya 0,0001); `training.epochs` tetap 30. `train.py` menolak melanjutkan _checkpoint_ yang dilatih dengan lr berbeda dari config, karena memuat state optimizer ikut memulihkan lr lama.
- `models/stc_rppg/train.py`: rugi domain waktu dan domain frekuensi dicatat terpisah per epoch, di layar dan di `riwayat_pelatihan.csv` dalam folder _checkpoint_ (beserta lr dan jenis rugi frekuensi).
- Jendela jalur wajah menjadi 90 _frame_ (3 detik pada 30 fps) dengan geser 15 _frame_, sebelumnya 150 _frame_: `data.window_frames` di `models/st_gcn_graph_tran/config.yaml` dan nilai bawaan `train.py`, serta `clip_len_stgcn` di `config/default.yaml` dan `inference.py`. _Checkpoint_ ST-GCN lama tetap dapat dimuat karena bobot tidak bergantung pada panjang jendela, tetapi dilatih pada 150 _frame_.
- `communication/` mengikuti kontrak IPC 2.0.0 di MoodIn-master: field wajib `schema_version`, `session_id`, dan `ts` (integer milidetik) di semua payload; `decision_margin` menggantikan `confidence`; `simulated` dan `physio_used` ikut dikirim; arah `moodin/ui/command` (`command`) dari antarmuka ke mesin inferensi; opsi TLS dan port 8883 dihapus sesuai ADR-10; topik baru `moodin/gesture/event` (`GestureEvent`, `publish_gesture`). **[lintas repo]** Isi `presence` dan `signal/quality` belum selaras kontrak.
- `data/loaders/ubfc_rppg.py`: cap waktu `ground_truth.txt` boleh sama berurutan (ditemukan di 9 dari 42 subjek DATASET_2), tetapi cap waktu turun ditolak dengan indeks dan nilainya. `gabung_duplikat()` merata-rata PPG dan HR pada cap waktu yang sama; `seragam(fs)` menginterpolasi PPG ke kisi waktu seragam (fs dari fps video, atau median selisih cap waktu); `fs` dihitung dari cap waktu unik. Sebelumnya `fs` melempar ValueError pada subjek dengan cap waktu ganda sehingga V3b berhenti. `v3b_chrom_ubfcrppg.py` kini memakai acuan yang dicuplik ulang ke fps video, melewati subjek yang videonya terbaca kurang dari 99 persen frame atau acuannya gagal dibaca (status per subjek di ringkasan), dan mencatat jumlah cap waktu ganda serta celah terpanjang.
- `models/stress/hrv.py`: opsi `jarak_relatif_hr` (bawaan mati, `null` di `config.yaml`) menaikkan jarak minimum antarpuncak menjadi pecahan periode HR dominan jendela (Welch 0,75-3 Hz, memilih fundamental bila harmonik kedua lebih kuat). `v4_fitur_ubfcphys.py --banding-jarak 0.6` menambah varian berakhiran `_jarak0.6` tanpa mengubah config.
- `scripts/validasi/v1_nme_300w.py`: beberapa kalibrasi sekaligus (`--kalibrasi afewva=... 300w=...`), `--kandidat` untuk memilih kandidat, `--bagian K/N` dan `--gabung` untuk memecah 600 gambar ke beberapa proses lalu menggabungkan ringkasannya. CSV per gambar memuat waktu proses (`ms`).
- `communication/` mengikuti kontrak IPC 2.1.0: topik `moodin/voice/request`, `moodin/voice/event`, `moodin/weather/current` beserta `VoiceRequest`, `VoiceEvent`, `WeatherCurrent`; `MoodInMqttClient.subscribe()` dan `publish_json()` untuk topik tambahan, dengan langganan yang dipulihkan setelah sambung ulang. **[lintas repo]** ADR-17 dan kontrak 2.1.0 di MoodIn-master; Interface-App membaca topik baru.
- `docs/setup-windows.md`: jalur folder `C:\Users\Jeremia\MoodIn`, dan bagian perbaikan venv setelah folder induk diganti nama (peluncur `.exe` dan `activate.bat` menyimpan jalur absolut; `pip install -e .` memang tidak dipakai karena repo tidak dipaketkan).
- Kunci dependensi untuk 96 peringatan Dependabot (tiga paket di enam berkas): `onnx` 1.16.2 ke 1.22.0, `protobuf` 4.25.5 ke 4.25.8, `pytest` 8.3.4 ke 9.0.3, di `requirements/constraints.txt`, `requirements.txt`, `requirements-jetson.txt`, dan `requirements-dev.txt`. Satu peringatan `protobuf` (GHSA-7gcm-g887-7qv7, perbaikan di 5.29.6) tetap terbuka karena mediapipe 0.10.14 meminta protobuf di bawah 5.

### Ditambahkan

- `models/stress/hrv.py`: opsi `cek_harmonik` (bawaan mati, hanya bersama `jarak_relatif_hr`); f0/2 dipakai sebagai HR dominan hanya bila harmonik ketiganya ada. `v4_fitur_ubfcphys.py` menambah `--cek-harmonik` dan `--panjang`. `scripts/validasi/v2_diagnosa.py` menghitung matriks kebingungan lima kategori dari bobot V2 yang sudah ada tanpa melatih ulang. `scripts/uji_kamera_ganda.py` memilih mode sensor IMX219 (`--imx219-mode 1640x1232@30` atau `1280x720@60`) dan menskalakan frame di nvvidconv; `layanan.gestur.pipa_csi` menerima ukuran keluaran opsional. Usulan workflow CI `.github/workflows/uji.yml` (pytest tanpa data, Python 3.12).
- Kartu dataset `data/dataset_cards/ubfc-phys.md`. Kartu `pure.md` yang sebelumnya kosong kini berisi.
- `CHANGELOG.md` dan `docs/arsip-gemastik/README.md`.
- `.github/readme/`: gambar README (banner, ikon, wajah suasana hati) beserta `KREDIT.md`. **[lintas repo]** Bagian dari Fase B2 di semua repo.
- `models/stc_rppg/constants.py` (`HR_BAND_HZ`) sebagai satu-satunya tempat pita denyut jantung.
- `tests/test_hr_band.py`: uji respons filter, estimasi BPM, bin pita pada rugi, dan penolakan kunci config lama. Jalankan dengan `python -m unittest tests.test_hr_band -v` dari root repo.
- `tests/test_loss_freq.py`: uji estimasi HR terdiferensialkan, rugi MAE HR, arah gradien, pilihan KL-PSD, dan pembacaan config.
- Modul dataset afek untuk jalur wajah: `data/loaders/afew_va.py`, `data/loaders/disfa.py`, `data/loaders/openface_csv.py` (pembanding luring), `data/loaders/affect_landmark_dataset.py`, `data/loaders/subject_split.py`, `data/preprocessing/affect_windows.py`, `evaluation/affect_metrics.py`, `models/st_gcn_graph_tran/labels_tabel33.py`, `models/st_gcn_graph_tran/au_va_heads.py`, serta kartu dataset `afew-va.md` dan `disfa.md`. Data dataset tidak disimpan di repo; skrip menolak folder keluaran di dalam repo.
- `models/st_gcn_graph_tran`: `head_type: au_va` (kepala AU dan VA sejajar, rugi bermask) di samping `va`, `class`, dan `dual`; `model.au_list` di `config.yaml`. Bawaan tetap `va`.
- `requirements-dev.txt` (pytest) dan uji `tests/test_affect_datasets.py`, `tests/test_stgcn_au_va.py`. Jalankan `python -m pytest tests -q`.
- Docstring `labels_tabel33.py` dan kartu dataset AFEW-VA serta DISFA diringkas ke tingkat tinggi; pemeriksaan folder keluaran di `afew_va.py` dan `disfa.py` memakai `Path.is_relative_to`.
- `models/st_gcn_graph_tran`: `data.mood_rule` di `config.yaml` (bawaan `tabel33`, pilihan `lingkaran` untuk arsip GEMASTIK). Pelatihan menghitung ulang label mood lewat `MoodRuleDataset` tanpa mengubah `expression_video_loader.py`; `evaluate_va` menerima `mood_fn` dan mengeluarkan sampel di celah aturan dari metrik mood; rugi klasifikasi mengabaikan celah itu. `labels.py` tetap ada.
- `models/fusion/late_fusion.py`: mood hanya dari jalur wajah dan dipetakan dengan aturan Tabel 3.3 (`mood_rule: tabel33`, `lingkaran` untuk arsip); HR dan HRV hanya diteruskan ke payload dan tidak lagi dicampur ke arousal; `physio_to_arousal` dihapus. Skor `confidence` diganti `decision_margin` (heuristik jarak ke batas kategori, bukan peluang), dengan histeresis khusus tampilan. Field MQTT `confidence` pada kontrak v1 diisi `decision_margin` sampai kontrak v2. Overlay `inference.py` menulis "Margin".
- `models/st_gcn_graph_tran/mood_rules.py`: mode `label` dan `prediction`, `boundary_distance`, `decision_margin`, dan `MoodDisplayHysteresis`; modul tidak lagi bergantung pada torch. `evaluate_va` menerima `pred_mood_fn`.
- `data/dataset_cards/label-harmonization.md` diringkas ke tingkat tinggi.
- Pilihan backend kamera `camera_backend: csi | uvc` di `config/default.yaml` (bawaan `csi`); `uvc` membuka kamera lewat V4L2 dengan YUYV 640 × 480 pada 30 fps (usulan Logitech C920, ADR-15 di MoodIn-master). Modul baru `data/acquisition/` (`camera.py`, `frame_stats.py`). **[lintas repo]** Dokumentasi di Hardware-Connections.
- `scripts/kunci_kontrol_uvc.sh` dan `config/uvc_kontrol.conf`: mengunci frekuensi jala-jala, eksposur, _white balance_, dan fokus pada kontrol yang tersedia saja. `scripts/uji_banding_kamera.py`: uji banding kamera yang hanya menulis CSV (selang antar-frame, frame hilang, kecerahan ROI per 10 detik), tanpa menyimpan frame.
- Lingkungan Windows dengan GPU: `requirements/windows-gpu.txt`, `requirements/windows-nodeps.txt` (mediapipe dipasang `--no-deps`), dan `requirements/constraints.txt` (Python 3.12; numpy 1.26.4, mediapipe 0.10.14, satu paket OpenCV; torch dipasang terpisah dari indeks cu124). `scripts/cek_lingkungan.py` mencetak versi dan backend kamera tanpa membuka kamera. Panduan `docs/setup-windows.md`; `.venv-gpu/` diabaikan git.
- Temuan audit 22 Nov: `data/preprocessing/landmark_map.py` menjadi satu-satunya sumber peta MediaPipe -> iBUG-68 dengan dua varian (`A` untuk `inference.py`, `B` untuk ekstraksi dataset; berbeda di titik 0, 17, 26), menunggu uji NME. `data/preprocessing/au_scale.py`: konversi skala AU 0..5 <-> 0..1 yang menolak skala salah; `au_report` kini menolak masukan 0..5. `read_openface_image_csv` dan `best_face` untuk CSV OpenFace FaceLandmarkImg. `AffectLandmarkDataset(return_frame_mask=True)` dan `STGCN_GraphTransformer.forward(x, frame_mask)`: frame padding diabaikan Transformer dan _pooling_ temporal. `scripts/validasi/laporan_padding_afew.py`.
- `models/stc_rppg/ditac.py` ditulis ulang mengikuti persamaan DiTAC di paper rujukan (keluaran x̃·Φ(x), T monoton linear sepotong-sepotong, setara GELU saat inisialisasi). Bentuk parameter `theta_raw` sama, tetapi _checkpoint_ STC-rPPG lama dilatih dengan aktivasi versi lama sehingga keluarannya berbeda. `tests/test_ditac.py` ditulis ulang sebagai uji pytest; `tests/main.py` diganti `tests/test_stcrppg_shape.py`.
- Modul gestur tangan `interaction/` (usulan, ADR-16 di MoodIn-master): fitur tangan ternormalisasi, cubit dengan histeresis dua ambang, filter One Euro, mesin keadaan diam/menunjuk/memilih, telapak ditahan 1 detik untuk kembali, nonaktif selama fase ukur, dan pesan `moodin/gesture/event`. `scripts/demo_gestur.py` untuk webcam laptop (tanpa menyimpan frame; `--mqtt` opsional). Uji `tests/test_gestur.py` memakai titik sendi sintetis.
- Validasi lokal (sebagian): `docs/jejak-diagram.md` (blok diagram arsitektur ke kode, uji, dan metrik); `scripts/validasi/` berisi V1 NME 68 landmark pada 300-W, V3 CHROM pada UBFC-Phys terhadap BVP kontak (video dibaca streaming), V5 ekspor ONNX opset 17 beserta skrip TensorRT dan kalibrasi INT8 untuk Jetson, dan laporan padding AFEW-VA. `data/preprocessing/chrom.py` sebagai pembanding rPPG klasik. Semua keluaran wajib di luar repo.
- `docs/cloud-training.md`: cloud (Kaggle, Colab lewat WSL2) hanya untuk data sintetis atau dataset yang lisensinya mengizinkan; larangan untuk Aff-Wild2, DISFA, video UBFC, dan data partisipan. `notebooks/kaggle_latih_stgcn.ipynb` ditandai DIBLOKIR sampai lisensi AFEW-VA dicek.
- Windows: filter One Euro tidak lagi berhenti dengan galat bila cap waktu tidak naik (resolusi `time.monotonic` sekitar 15,6 ms); nilai terakhir dikembalikan dan kejadiannya dihitung. Demo gestur dan uji banding kamera memakai `time.perf_counter`. Tiga uji `kunci_kontrol_uvc.sh` dilewati di Windows. `pyproject.toml` memberi `pythonpath = ["."]` untuk pytest.
- `scripts/demo_gestur.py`: panel legenda gestur (menunjuk, cubit, telapak ditahan dengan bilah kemajuan, tangan hilang) yang menyorot gestur terbaca, simulasi fase ukur 60 detik dengan hitung mundur (tombol m), dan pesan pilihan. Rancangan zoom (cubit lalu geser vertikal) di balik `--zoom` / `SetelanGestur.zoom_aktif`, bawaan mati dan tidak dikirim lewat MQTT karena belum ada di kontrak 2.0.0.
- `scripts/demo_gestur.py` berhenti dengan rapi lewat q, Esc, tombol silang jendela, atau Ctrl+C; kamera, pelacak, jendela, dan MQTT selalu ditutup. Satu baris petunjuk dicetak saat mulai. Demo berhenti dengan pesan bila kamera gagal mengirim 30 frame berturut-turut.
- V1 diulang dengan metode yang lebih adil: status terdeteksi dan cocok (IoU kotak >= 0,3), NME rerata dan median hanya pada wajah yang cocok, NME per wilayah, kandidat dlib HOG dan YuNet + dlib. `scripts/validasi/README.md` mencatat sumber dan lisensi dlib-bin, model 68 titik, YuNet, dan OpenFace.
- `scripts/validasi/v2_afew_stgcn.py`: ST-GCN kepala valensi-arousal pada AFEW-VA (landmark acuan), GroupKFold per aktor, seed tetap, epoch tetap, mask padding; melaporkan CCC per lipatan, akurasi lima kelas Tabel 3.3, waktu latih, dan VRAM puncak. Bobot hanya di folder keluaran di luar repo.

- Kepala AU ST-GCN memakai AU1, AU4, AU6, AU12 (bimbingan 24 November 2026; AU7 diganti AU1). `model.au_list` dan `model.au_sumber` di `config.yaml`. `models/st_gcn_graph_tran/au_labels.py` memetakan nomor AU ke kolom DISFA (intensitas 0..5) dan Aff-Wild2 (kemunculan 0/1). `build_model` menolak `au_list` yang memuat AU tanpa label di sumber yang dipilih. Uji `tests/test_au_labels.py`.

- `scripts/validasi/v1_kalibrasi_yunet.py`: parameter geser dan skala yang memetakan kotak YuNet ke gaya kotak HOG dlib, dipasang pada bagian latih 300-W (folder uji ditolak). V1 menerima `--kalibrasi` dan menambah kandidat `yunet_dlib_kalibrasi`.
- `scripts/validasi/waktu_landmark.py`: waktu per frame pada video 640x480 untuk dlib HOG, YuNet + dlib, dan pelacakan antarframe (deteksi tiap N frame, kotak mengikuti landmark). Frame tidak disimpan; hasil JSON di luar repo.

- ST-GCN susunan rancangan Pra-TA (B.3, ISU-100): `config.yaml` memakai empat unit 64-64-128-128, stride 2 di unit ke-3, tanpa Transformer temporal, dropout unit 0,5 (sekitar 0,48 juta parameter; susunan lama sekitar 3,07 juta). Konstruktor `STGCN_GraphTransformer` menerima `channels`, `strides`, `use_transformer`, dan `block_dropout`; nilai bawaannya tetap susunan lama agar bobot yang sudah ada masih bisa dimuat. `inference.py` belum beralih (ISU-103). Uji `tests/test_stgcn_b3.py`.
- V2 memakai susunan dari `config.yaml` (bawaan B.3; `--arsitektur lama` untuk pembanding) dan menambah F1 makro, akurasi seimbang atas kelas yang hadir di label uji, pembanding kelas mayoritas lipatan latih, serta sebaran label dan prediksi dengan nama kelas. Nama berkas keluaran memuat arsitektur.

- Jalur stres, bagian fitur (tugas C): `models/stress/hrv.py` menghitung puncak pulsa, IBI dengan penyaring rentang fisiologis dan median lokal, fitur domain waktu (MeanNN, SDNN, RMSSD, MeanHR), serta LF, HF, LF/HF (Welch pada IBI terinterpolasi atau Lomb-Scargle) yang hanya aktif untuk jendela minimal 120 detik. Uji `tests/test_hrv.py` dengan sinyal sintetis ber-IBI diketahui.
- V4 UBFC-Phys tahap data dan fitur: `data/loaders/ubfc_phys.py`, `scripts/validasi/v4_unduh_ubfcphys.py` (sinyal 56 subjek, pilih 10 test + 10 ctrl, video satu per satu lalu dihapus), dan `scripts/validasi/v4_fitur_ubfcphys.py` (tabel fitur jendela 60 dan 120 detik, baseline dari awal T1). Pemetaan kelas ditandai asumsi. MLP ordinal dan LOSO bersarang belum masuk repo.

- Kalibrasi YuNet ke kotak HOG dlib dari 25 November 2026 tidak sah: folder latih yang dipakai berisi salinan citra uji V1 (01_Indoor, 02_Outdoor) dengan nama folder lain, sehingga penjaga nama folder tidak menangkapnya. Angka `yunet_dlib_kalibrasi` dari run itu tidak dipakai. `v1_kalibrasi_yunet.py` kini menghitung sha1 semua citra uji V1 dan berhenti bila ada citra latih yang isinya sama atau namanya sama dengan citra uji, melewati folder `ibug`, menerima `--sumber afewva` (satu frame tengah per klip AFEW-VA, bergiliran antaraktor), dan `--tandai-tidak-sah` untuk menandai berkas kalibrasi lama. `baca_kalibrasi` menolak berkas berstatus tidak sah.
- `config/paths.example.yaml`: lokasi data lokal (UBFC-rPPG, UBFC-Phys, 300-W, AFEW-VA, keluaran, model). Skrip validasi membaca `config/paths.local.yaml` (diabaikan git) sebagai nilai bawaan; argumen eksplisit tetap menang.
- `scripts/manifest_data.py`: jumlah berkas, ukuran, hash per dataset, dan duplikat lintas folder. `data/loaders/ubfc_rppg.py` dan `scripts/validasi/v3b_chrom_ubfcrppg.py` (CHROM pada UBFC-rPPG DATASET_2, MAE dan RMSE HR per subjek terhadap PPG kontak).

- V4 dan `models/stress/hrv.py`: `analisis_jendela` memberi alasan penolakan (sinyal datar, denyut kurang, IBI di luar rentang, artefak median lokal, IBI valid kurang dari 3) beserta hitungan tiap tahap. Sinyal diinterpolasi kubik ke `fs_puncak` (bawaan 256 Hz) sebelum deteksi puncak. `SetelanHRV.min_frekuensi_s` diganti `min_lf_s`.
- `models/stress/config.yaml`: fitur HRV, panjang jendela 60, 90, 120 s, `min_lf_s`, `fs_puncak`, durasi baseline 90 s, dan durasi fase ukur. Nilai yang menunggu bimbingan ditandai KK-HRV dan KK-JENDELA.
- `v4_fitur_ubfcphys.py` membaca config itu: baseline dari 90 s pertama T1, jendela Normal hanya dari sisa T1, ringkasan jendela valid dan alasan penolakan per kelas dan per subjek, dan `--banding-interpolasi` untuk membandingkan 64 Hz asli dengan 256 Hz.
- `models/stc_rppg/__init__.py` memuat kelas model saat diakses, sehingga `constants` dan `postprocessing` bisa diimpor tanpa torch.

- `ml_pipeline/guard.py` (salinan pustaka plugin ml-pipeline, Apache-2.0, lisensi di `ml_pipeline/LICENSE-guard.txt`) dan `scripts/validasi/profil_v4.py` untuk profil data dan gambar EDA dari CSV fitur V4 di laptop. Catatan gerbang dan statistik data di `ml_pipeline/` diabaikan git.
- `models/stc_rppg/train.py` memuat checkpoint lewat `muat_checkpoint` dengan `weights_only=True` (ISU-106). Uji `tests/test_muat_checkpoint.py`.
- `waktu_landmark.py` mencatat versi OpenCV (beserta dukungan CUDA dan GStreamer), dlib, dan JetPack di keluaran.
- `layanan/` (usulan, ADR-17): proses terpisah `layanan.gestur` (kamera `sim`, `webcam:N`, atau `csi:N` lewat `nvarguscamerasrc`; diam selama fase ukur), `layanan.suara` (Google STT/TTS di balik `MOODIN_SUARA`, bawaan mati; hanya niat yang dikirim, audio dan teks dibuang di memori), dan `layanan.cuaca` (tomorrow.io di balik `MOODIN_CUACA`, kunci dari `TOMORROW_API_KEY`, cache dan tanda `stale`). Semua punya mode simulasi dan `--tanpa-broker`. `requirements/layanan-opsional.txt` untuk mode google.
- `interaction/tangan_sintetis.py`: titik sendi tangan sintetis untuk uji dan simulasi gestur (dipindah dari `tests/test_gestur.py`).
- `scripts/uji_kamera_ganda.py`: FPS C920 (V4L2) dan IMX219 (CSI) bersamaan, serta beban CPU, GPU, dan suhu saat MediaPipe Hands dan pelacak landmark berjalan. Untuk Jetson; belum dijalankan.
- Uji `tests/test_ubfc_rppg_cap_waktu.py`, `tests/test_v1_bagian.py`, `tests/test_layanan.py`, `tests/test_uji_kamera_ganda.py`, dan uji jarak puncak di `tests/test_hrv.py`.
- `scripts/validasi/v1_irisan.py`: NME beberapa kandidat landmark V1 pada irisan citra yang wajahnya ditemukan benar oleh semua kandidat, dengan tingkat gagal per kandidat atas semua citra dilaporkan terpisah. `scripts/validasi/v4_diagnosa_jarak.py`: per jendela V4, frekuensi dominan sebelum dan sesudah aturan subharmonik, HR acuan dari deteksi bawaan, jarak puncak, dan alasan tolak dengan dan tanpa opsi `jarak_relatif_hr`. Uji `tests/test_v1_irisan.py` dan `tests/test_v4_diagnosa.py`.

### Dipindah

- Dokumen kerja era GEMASTIK di `docs/` ke `docs/arsip-gemastik/`.
- Notebook CK+ ke `notebooks/arsip-gemastik/`. Notebook hasil uji di Kaggle diberi nama tanpa spasi (`ck_plus_stgcn_kaggle_hasil_uji_kaggle.ipynb`).
- Kedua notebook kini meng-_clone_ repo pada tag `gemastik-xix-2026`, bukan branch default, agar tetap cocok dengan kode era itu.

### Dihapus

- 12 berkas _placeholder_ kosong (0 byte): tiga notebook yang tidak valid, `evaluation/metrics.py`, `data/preprocessing/clahe_roi.py`, kartu dataset AffectNet dan CK+, tiga berkas `evaluation/results/*.json`, `tests/test_models.py`, dan `tests/test_preprocessing.py`.
- Bobot dummy `weights/dummy_stgcn.pth` dan `weights/dummy_stcrppg.pth` dikeluarkan dari pelacakan git; berkasnya tetap ada di disk laptop. Buat ulang dengan `python generate_dummy.py`.
  - **[lintas repo]** Klon di Jetson akan kehilangan kedua berkas itu saat `git pull`. Jalankan `python3 generate_dummy.py` sesudahnya.

## [gemastik-xix-2026] — 2026-10-27

Arsip akhir era GEMASTIK XIX 2026 (tim VisionaryX). Tag menunjuk commit `43b4756` (8 Agustus 2026).

Isi utama:

- STC-rPPG beserta pemuat dan skrip persiapan UBFC-rPPG;
- cabang ekspresi ST-GCN + Graph Transformer pada 68 _landmark_ yang dipetakan dari MediaPipe 468;
- fusi _late fusion_ valensi-_arousal_;
- klien MQTT dengan kontrak v1.0.0;
- `inference.py` untuk Jetson dengan mode demo;
- notebook pelatihan CK+ di Kaggle;
- skrip diagnosis kamera dan daya untuk Jetson.

[Unreleased]: https://github.com/MoodInBME/Software-Architecture/compare/gemastik-xix-2026...HEAD
[gemastik-xix-2026]: https://github.com/MoodInBME/Software-Architecture/tree/gemastik-xix-2026
