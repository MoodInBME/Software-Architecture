# ECG acuan PC-80B

Monitor ECG PC-80B (disebut juga Holter di skrip ini) adalah acuan ECG di laboratorium. Alat merekam sendiri pada 150 Hz dan menyimpan berkas di perangkatnya. Berkas lalu disalin dan disinkronkan dengan rekaman Jetson secara luring; tidak ada sambungan nirkabel antara keduanya.

`scp_ke_csv.py` mengubah berkas SCP-ECG dari PC-80B menjadi CSV sinyal, CSV IBI, dan ringkasan JSON. Cara membaca berkas mengikuti skrip konversi dari Calon Dosen Pembimbing 1 (bimbingan 8 Des 2026). Salinan skrip asli disimpan di luar repo (`_pribadi_bukan_repo/holter_bu_nada/`) dan tidak dipublikasikan sebelum ada izin.

```
python -m scripts.ecg.scp_ke_csv <berkas1.SCP> [<berkas2.SCP> ...] --kode P01 \
    --mulai 2027-04-26T13:05:12 --keluaran <folder lokal di luar repo>
python -m scripts.ecg.scp_ke_csv <berkas.SCP> --kode P01 --keluaran <folder> --hanya-cek
```

## Yang dicek

| Cek | Peringatan bila |
| --- | --- |
| Tanda `SCPECG` di 30 byte pertama | tidak ada: berkas ditolak |
| Interval sampel byte 190-191 | bernilai 0, sehingga fs memakai cadangan 150 Hz |
| Panjang berkas | lebih dari 9197 byte: sampel setelah 4500 tidak terbaca (rekaman terpotong) |
| Panjang berkas | kurang dari 4500 sampel |
| fs antarberkas satu sesi | berbeda: berkas tidak disambung |

Offset tetap (data mulai byte 196, 12 bit) belum diperiksa terhadap header Section 6 SCP-ECG dan tidak menangani data terkompresi Huffman. Sebelum sesi data primer, uji dengan satu rekaman: durasi di ringkasan harus sama dengan durasi yang ditampilkan perangkat Holter.

## Puncak R dan IBI

- Filter pita 5-20 Hz (Butterworth orde 2, zero-phase), polaritas QRS dideteksi otomatis.
- Jarak minimum puncak 0,25 detik, prominence relatif terhadap persentil 99.
- Posisi puncak diperhalus dengan interpolasi parabolik tiga titik. Pada 150 Hz satu sampel 6,7 ms.
- IBI di luar 333-1500 ms ditandai `valid = 0`, tidak dibuang.

## Privasi

- CSV hanya memuat kode subjek pseudonim (`--kode`, huruf dan angka, maksimal 15 karakter). Inisial, jenis kelamin, dan usia tidak ditulis. Skrip asli menulis ketiganya di setiap baris.
- `--keluaran` ditolak bila berada di dalam repo.
- Data ECG partisipan hanya diolah luring di perangkat lokal, setelah ethical clearance KEP ITS terbit (ADR-14).

## Sinkronisasi dengan video

Di awal setiap sesi laboratorium:

1. Catat jam mulai rekaman Holter (detik) dan jam Jetson pada saat yang sama. Contoh: foto layar Holter dan terminal `date +%H:%M:%S.%N` dalam satu bingkai, lalu foto dihapus setelah angka dicatat.
2. Isi `--mulai` dengan jam Holter. Kolom `timestamp` di CSV lalu bisa dicocokkan dengan timestamp frame Jetson.
3. Selisih jam kedua perangkat dicatat di lembar sesi dan dikoreksi saat analisis.

Pertanyaan untuk Bu Nada: merek dan tipe Holter, laju sampel, dan apakah satu sesi menghasilkan satu atau banyak berkas SCP.

## Tes

`tests/test_scp_ke_csv.py` memakai byte sintetis (tanpa data peserta): fs, skala mV, peringatan, penolakan berkas bukan SCP, puncak R parabolik, polaritas terbalik, dan CLI.
