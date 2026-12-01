# `layanan/` — proses pendukung antarmuka cermin

Status: **usulan** (ADR-17 di MoodIn-master berstatus Diusulkan). Peta proses dan topik ada di ADR-17 dan kontrak IPC 2.1.0.

| Proses | Modul            | Menerbitkan                         | Mendengarkan           | Mode                                                     |
| ------ | ---------------- | ----------------------------------- | ---------------------- | -------------------------------------------------------- |
| Gestur | `layanan.gestur` | `moodin/gesture/event`              | `moodin/ui/command`    | `--kamera sim`, `webcam:N`, `csi:N`                      |
| Suara  | `layanan.suara`  | `moodin/voice/event`                | `moodin/voice/request` | `MOODIN_SUARA` = `mati` (bawaan), `simulasi`, `google`   |
| Cuaca  | `layanan.cuaca`  | `moodin/weather/current` (retained) | -                      | `MOODIN_CUACA` = `mati` (bawaan), `simulasi`, `tomorrow` |

Semua proses juga menerbitkan status `online` dan LWT `offline` di `moodin/presence`.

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
| `TOMORROW_API_KEY`                     | kunci tomorrow.io                | tidak pernah dicetak; galat jaringan menyamarkannya                     |
| `MOODIN_LOKASI`                        | `lintang,bujur`                  | untuk cuaca; lintang negatif di argumen ditulis `--lokasi=-7.28,112.79` |

Jangan menulis nilai-nilai ini ke berkas di repo. Di PowerShell 7, isi untuk sesi berjalan saja tanpa menampilkan kunci: `$env:TOMORROW_API_KEY = Read-Host -AsSecureString | ConvertFrom-SecureString -AsPlainText`.

## Privasi

- Gestur: frame dan titik sendi tangan hanya hidup satu iterasi di memori. Yang dikirim hanya posisi kursor dan jenis peristiwa.
- Suara: audio direkam ke memori paling lama `listen_s` detik (0,5 sampai 10), dikirim ke Google STT, lalu dibuang bersama teksnya. Yang dikirim lewat MQTT hanya niat (`mulai_sesi`, `lihat_hasil`, `kembali`, `cuaca`, `latihan_napas`, `tidak_dikenal`). Mode `google` mengirim audio ke server Google; ini perlu dicantumkan di protokol KEP ITS sebelum dipakai dengan partisipan.
- Cuaca: hanya lokasi tetap perangkat yang dikirim ke tomorrow.io. Cache hanya berisi data cuaca.

## Paket opsional

Mode `google` butuh `requirements/layanan-opsional.txt`. Mode simulasi tidak butuh paket tambahan di luar `paho-mqtt` dan, untuk `--kamera webcam`, `opencv` dan `mediapipe`.
