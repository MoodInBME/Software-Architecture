# `layanan/` — proses pendukung antarmuka cermin

Status: **usulan** (ADR-17 di MoodIn-master berstatus Diusulkan). Peta proses dan topik ada di ADR-17 dan kontrak IPC 2.2.0.

| Proses | Modul | Menerbitkan | Mendengarkan | Mode |
| --- | --- | --- | --- | --- |
| Inferensi | `layanan.inferensi` | `moodin/inference/result`, `moodin/signal/quality` | `moodin/ui/command` | `MOODIN_INFERENSI` = `sim` (bawaan), `nyata` |
| Gestur | `layanan.gestur` | `moodin/gesture/event` | `moodin/ui/command` | `--kamera sim` (bawaan) atau `MOODIN_GESTUR_KAMERA`, `webcam:N`, `csi:N` |
| Suara | `layanan.suara` | `moodin/voice/event` | `moodin/voice/request`, `moodin/ui/command`, `moodin/inference/result` | `MOODIN_SUARA` = `simulasi` (bawaan), `mati`, `google` |
| Cuaca | `layanan.cuaca` | `moodin/weather/current` (retained) | - | `MOODIN_CUACA` = `mati` (bawaan), `simulasi`, `tomorrow`, `otomatis` |

Semua proses juga menerbitkan status `online` dan LWT `offline` di `moodin/presence`.

## Di Jetson

`scripts/jalan_jetson.sh` menjalankan keempat layanan dengan setelan Jetson (C920 untuk wajah, IMX219-120 `csi:0` untuk gestur, cuaca nyata bila `TOMORROW_API_KEY` ada, suara Google bila `GOOGLE_APPLICATION_CREDENTIALS` menunjuk berkas yang ada), lalu aplikasi Flutter. Semua proses dihentikan saat skrip berakhir. Bawaan tiap modul tetap simulasi, jadi laptop tidak gagal tanpa argumen.

## Perubahan sesi 19

- **Cuaca.** Mode `otomatis` memilih `tomorrow` bila kunci ada, selain itu `simulasi`. Saat mulai, pesan retained lama dihapus (payload kosong, retain), dan cache dari sumber lain diabaikan. Penyebab lencana global "Data simulasi" di Jetson 7 Des: pesan cuaca simulasi yang di-retain broker tetap terkirim setelah layanan pindah mode. Interface-App juga tidak lagi memakai cuaca untuk lencana global.
- **Suara.** Dialog dua arah: sapaan saat UI mengirim `wake`, pemberitahuan saat `start_session`, dan hasil inferensi dibacakan (hasil simulasi disebut simulasi, gerbang mutu gagal meminta ulang). Matikan dengan `--tanpa-dialog`.
- **Gestur.** `MOODIN_GESTUR_KAMERA` mengganti bawaan `sim` tanpa mengubah kode.
- **Kamera** (sesi 20): kamera wajah di layanan inferensi dibuka YUYV 640x480 30 FPS lewat V4L2; bila driver memberi format lain, layanan berhenti dengan pesan format yang dipakai. Kamera gestur `webcam:N` memakai format bawaan driver kecuali `--fourcc` diisi; `csi:N` lewat GStreamer.
- **Area aktif gestur** (sesi 20): `--area x0,x1,y0,y1` atau berkas JSON `--berkas-area` (bawaan `MOODIN_GESTUR_AREA`). `--kalibrasi-area 15` merekam posisi tangan 15 detik dan menulis ROI ke berkas itu; yang ditulis hanya angka batas.
- **Mode dokumentasi** (`layanan/dokumentasi.py`, adendum ADR-14): `--mode-dokumentasi` di gestur dan inferensi, hanya menyala bila `MOODIN_MODE_DOKUMENTASI=1` juga diisi. Pratinjau dengan 68 landmark wajah atau 21 titik tangan untuk tangkapan layar peneliti sendiri. Tidak ada frame yang disimpan; tes memeriksa tidak ada `imwrite`, `VideoWriter`, atau penyimpanan lain di modul kamera.
- **Inferensi.** Fase ukur 120 detik. Landmark diletakkan pada grid 30 Hz dari timestamp, window dengan frame gagal lebih dari 10 persen dibuang, celah diisi seperti data training (`fill_missing`). Detektor YuNet 2026may lewat ONNX Runtime (`data/preprocessing/yunet_ort.py`).

## Log waktu sesi (sesi 21)

`layanan/log_sesi.py` dipakai layanan inferensi untuk lapis pertama sinkronisasi dengan ECG PC-80B. Setiap sesi ditulis ke satu berkas `<session_id>.jsonl` di `--log-sesi`, `MOODIN_LOG_SESI`, atau `~/moodin_runs/log_sesi` (di luar repo).

- Peristiwa: `perintah` (setiap perintah UI yang valid), `fase_ukur_mulai` (frame pertama), `fase_ukur_selesai`, dan `fase_ukur_batal` (`end_session`, atau `start_session` baru sebelum fase selesai).
- Setiap baris memuat `t_monotonik_s` dan jam sistem (`t_sistem_epoch_s`, `t_sistem_lokal`) berdampingan, jadi perubahan jam sistem di tengah sesi tetap terlihat.
- `fase_ukur_selesai` memuat HR fase ukur 120 detik, `quality_passed`, jumlah frame, serta median dan p95 jarak antar-frame dalam ms. `fase_ukur_batal` memuat jumlah frame dan jarak antar-frame.
- Isinya hanya angka. Tidak ada frame, landmark, atau sinyal (ADR-14). `session_id` dibersihkan sebelum dipakai sebagai nama berkas.
- Gagal menulis log hanya dicatat di stderr dan tidak menghentikan fase ukur.

Fase protokol TSST (istirahat awal, tugas, pemulihan) belum dikirim UI, jadi belum tercatat sebagai peristiwa tersendiri.

## Uji di PC tanpa kamera, mikrofon, kunci, atau broker

```powershell
.\.venv-gpu\Scripts\python.exe -m layanan.gestur --kamera sim --tanpa-broker --detik 7
.\.venv-gpu\Scripts\python.exe -m layanan.suara --mode simulasi --tanpa-broker --uji-dengar 3
.\.venv-gpu\Scripts\python.exe -m layanan.cuaca --mode simulasi --tanpa-broker --detik 3 --interval-s 1
.\.venv-gpu\Scripts\python.exe -m pytest tests\test_layanan.py -q
```

`--tanpa-broker` mencetak tiap pesan sebagai satu baris JSON. Dengan mosquitto lokal, ganti dengan `--broker localhost:1883`.

## Variabel lingkungan

| Nama                                   | Isi                              | Catatan                                                                 |
| -------------------------------------- | -------------------------------- | ----------------------------------------------------------------------- |
| `MOODIN_MQTT_USER`, `MOODIN_MQTT_PASS` | kredensial broker                | wajib di perangkat (ADR-10), opsional di laptop                         |
| `GOOGLE_APPLICATION_CREDENTIALS`       | jalur berkas akun layanan Google | berkas di luar repo; dibaca pustaka Google, tidak oleh kode ini         |
| `TOMORROW_API_KEY`                     | kunci tomorrow.io                | tidak pernah dicetak; error jaringan menyamarkannya                     |
| `MOODIN_LOKASI`                        | `lintang,bujur`                  | untuk cuaca; lintang negatif di argumen ditulis `--lokasi=-7.28,112.79` |

Jangan menulis nilai-nilai ini ke berkas di repo. Di PowerShell 7, isi untuk sesi berjalan saja tanpa menampilkan kunci: `$env:TOMORROW_API_KEY = Read-Host -AsSecureString | ConvertFrom-SecureString -AsPlainText`.

## Privasi

- Gestur: frame dan titik sendi tangan hanya hidup satu iterasi di memori. Yang dikirim hanya posisi kursor dan jenis peristiwa.
- Suara: audio direkam ke memori paling lama `listen_s` detik (0,5 sampai 10), dikirim ke Google STT, lalu dibuang bersama teksnya. Yang dikirim lewat MQTT hanya niat (`mulai_sesi`, `lihat_hasil`, `kembali`, `cuaca`, `latihan_napas`, `tidak_dikenal`). Mode `google` mengirim audio ke server Google; ini perlu dicantumkan di protokol KEP ITS sebelum dipakai dengan partisipan.
- Cuaca: hanya lokasi tetap perangkat yang dikirim ke tomorrow.io. Cache hanya berisi data cuaca.

## Paket opsional

Mode `google` butuh `requirements/layanan-opsional.txt`. Mode simulasi tidak butuh paket tambahan di luar `paho-mqtt` dan, untuk `--kamera webcam`, `opencv` dan `mediapipe`.
