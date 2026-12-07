# DISFA dan DISFA+

> Status Pra-TA (7 Des 2026): DISFA diterima dengan lisensi akademik pada 4 Des 2026 dan disimpan hanya di laptop penulis. Sumber label intensitas AU untuk kepala AU (AU1, AU4, AU6, AU12). DISFA+ belum diajukan.

| Butir           | DISFA                                                                          | DISFA+                                                                           |
| --------------- | ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- |
| Pengelola       | Mohammad H. Mahoor, University of Denver                                       | sama                                                                             |
| Akses           | Formulir perjanjian, dikirim pemilik                                           | Formulir terpisah                                                                |
| Isi             | 27 subjek, video stereo 1024 × 768 pada 20 fps saat menonton klip pemicu emosi | 12 AU, ekspresi diperagakan dan spontan                                          |
| Label           | Intensitas 0 sampai 5 untuk AU 1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26        | 12 AU, 5 tingkat                                                                 |
| Landmark bawaan | 66 titik                                                                       | lihat README setelah akses                                                       |
| Sitasi          | S. M. Mavadati dkk., IEEE Trans. Affective Computing 4(2), 2013                | M. Mavadati dkk., CVPR Workshops 2016 (prosiding, hanya sebagai rujukan dataset) |

## Catatan pemrosesan

- AU yang tidak dilabeli DISFA tidak diisi tebakan; label itu ditandai tidak tersedia.
- Landmark diekstrak ulang dengan ekstraktor cermin (YuNet lalu dlib 68 titik) dari video kamera kiri yang diperkecil ke 640 x 480, bukan memakai titik bawaan dataset. Frame tanpa wajah dicatat dan tidak diisi (`scripts/validasi/v7_disfa_landmark.py`).
- Titik bawaan DISFA (66, dari AAM) sama urutannya dengan iBUG-68 tanpa dua sudut bibir dalam (iBUG 60 dan 64, indeks mulai 0); dipakai hanya sebagai pembanding mutu ekstraksi.
- Laju frame: DISFA 20 fps. Jendela didefinisikan dalam detik (3 detik). Varian utama menginterpolasi trajektori landmark ke 30 Hz (90 titik waktu) dengan label AU tetangga terdekat; pembanding memakai 60 frame 20 fps tanpa interpolasi (`scripts/validasi/v7_disfa_au.py`).
- Pembagian data per subjek (SNxxx).
- Parser DISFA+ belum ditulis dan akan disusun setelah README resmi diterima.

## Pembanding OpenFace 2.0

OpenFace 2.0 (Baltrušaitis dkk., FG 2018, lisensi akademik nonkomersial) dapat dijalankan luring pada video DISFA sebagai pembanding intensitas AU. OpenFace sendiri dilatih memakai DISFA, sehingga angka pembanding ini tidak setara uji lintas dataset dan harus ditulis demikian. OpenFace tidak dipakai di runtime cermin.
