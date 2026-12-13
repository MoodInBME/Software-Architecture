# Sumber model pihak ketiga

Berkas model tidak disimpan di repo. Setiap perangkat (laptop dan Jetson) mengunduh dari sumber di bawah, lalu mencocokkan SHA-256 dengan:

```
python scripts/cek_model.py <berkas> [<berkas> ...]
```

Skrip keluar dengan kode 1 bila nama berkas tidak dikenal atau SHA-256 berbeda. Tabel di bawah dan tabel `MODEL` di `scripts/cek_model.py` harus sama; `tests/test_sumber_model.py` memeriksanya.

## Tabel

| Berkas                                  | Dipakai untuk                                                                           | Sumber resmi                                                                                                        | Ukuran (byte) | SHA-256                                                            |
| --------------------------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------- | ------------------------------------------------------------------ |
| `face_detection_yunet_2026may.onnx`     | Detektor wajah, jalur bawaan laptop dan Jetson (ONNX Runtime)                           | opencv_zoo, commit `26cc381e4d2594bb9f47a26eb8fd96c94a13660d`                                                       | 229738        | `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0` |
| `face_detection_yunet_2023mar.onnx`     | Detektor wajah lama (OpenCV 4.8 ke atas), dipakai ekstraksi DISFA dan V1 sampai sesi 18 | opencv_zoo, cabang `main`                                                                                           | 232589        | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `face_detection_yunet_2022mar.onnx`     | Tidak dipakai; dicatat sebagai acuan untuk memeriksa berkas di Jetson                   | opencv_zoo, commit `7e062e54cf5410c09b795ff71b4a255e58498c79` (dihapus dari `main` di commit `f12e127`, 6 Jun 2023) | 345478        | `50ef07f702a31741ca46a4c0d947773b64143b9362780237bf0d427d6c79bab7` |
| `shape_predictor_68_face_landmarks.dat` | 68 landmark dlib                                                                        | `http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2`, diekstrak                                        | 99693937      | `fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f` |

URL unduh langsung berkas YuNet (Git LFS):

```
https://media.githubusercontent.com/media/opencv/opencv_zoo/26cc381e4d2594bb9f47a26eb8fd96c94a13660d/models/face_detection_yunet/face_detection_yunet_2026may.onnx
https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
https://media.githubusercontent.com/media/opencv/opencv_zoo/7e062e54cf5410c09b795ff71b4a255e58498c79/models/face_detection_yunet/face_detection_yunet_2022mar.onnx
```

## Asal angka

- **SHA-256 YuNet** sama dengan `oid sha256` di berkas penunjuk Git LFS opencv_zoo (dibaca dengan `gh api repos/opencv/opencv_zoo/contents/...`, 10 Des 2026), dan sama dengan hasil `Get-FileHash` berkas yang diunduh ke laptop. Jadi berkas laptop identik dengan berkas resmi.
- **SHA-256 dlib** dihitung dari berkas laptop (unduhan 24 Nov 2026). dlib.net tidak menerbitkan checksum, jadi angka ini acuan antarperangkat, bukan bukti keaslian.
- **Lisensi.** README opencv_zoo menyatakan semua berkas di folder YuNet berlisensi MIT. Model 68 landmark dlib dilatih pada 300-W (iBUG); lisensi data 300-W melarang pemakaian komersial. Penelitian ini nonkomersial.

## Kenapa 2026may, bukan 2022mar

1. Jetson memakai OpenCV sistem 4.6 (untuk GStreamer CSI). `cv2.FaceDetectorYN` di OpenCV 4.6 hanya bisa memuat format keluaran lama (2022mar). Format 2023mar butuh OpenCV 4.8 ke atas.
2. Berkas 2022mar resmi gagal dimuat `cv2.FaceDetectorYN` OpenCV 4.10 di laptop: `Layer with requested id=-1 not found`. Jadi tidak ada satu berkas yang jalan lewat OpenCV di kedua perangkat.
3. Berkas 2022mar yang terpasang di Jetson 7 Des berasal dari repositori Hugging Face pihak ketiga dan melaporkan dua wajah pada gambar hitam dan noise (skor 0,8, 0,7, 0,6). SHA-256 berkas itu belum dicek terhadap tabel di atas.
4. 2026may adalah bobot 2023mar yang diekspor ulang dengan tinggi dan lebar dinamis. Lewat ONNX Runtime dengan dekode di `data/preprocessing/yunet_ort.py`, hasilnya sama dengan `FaceDetectorYN` OpenCV 4.10 + 2023mar: pada 441 gambar (300 gambar 300-W berisi 1505 wajah, 120 frame DISFA, 1 gambar hitam, 20 gambar noise, kanvas 640 x 480) jumlah wajah sama di semua gambar, selisih kotak maksimum 0,00015 px, selisih skor maksimum 1,3e-6. Gambar hitam dan noise: 0 wajah. Waktu CPU laptop mean 7,0 ms (ORT) vs 18,8 ms (OpenCV DNN).
5. Karena setara, landmark DISFA dan V1 yang diekstrak dengan 2023mar tidak perlu diekstrak ulang.

## Tes

- `tests/test_yunet_ort.py`: dekode dengan sesi tiruan (tanpa berkas model), dan uji gambar hitam serta noise 0 wajah bila `MOODIN_YUNET_MODEL` menunjuk berkas 2026may (dilewati bila tidak ada).
- `tests/test_sumber_model.py`: tabel ini sama dengan `scripts/cek_model.py`.
