# Lingkungan yang dibekukan

Berkas `beku_*.txt` adalah keluaran `pip freeze --local` dari lingkungan yang dipakai menjalankan uji pendahuluan. Isinya catatan, bukan daftar dependensi yang dipasang otomatis.

- `beku_laptop-venv-gpu.txt`: `.venv-gpu` laptop Windows (torch 2.5.1+cu124).
- `beku_jetson-venv-moodin.txt`: `~/venv-moodin` Jetson (tanpa torch).

Sampai sesi 18 berkas ini ada di `requirements/beku/`. GitHub membaca folder `requirements/` sebagai manifest pip, sehingga 44 dari 55 alert Dependabot (8 Des 2026) berasal dari freeze laptop: torch, setuptools, filelock, dan protobuf versi lama yang hanya ada di lingkungan pengembangan. Di folder ini nama berkas tidak mengandung `requirements` dan tidak berada di folder `requirements/`, jadi tidak diperlakukan sebagai manifest. Daftar dependensi yang benar-benar dipasang tetap di `requirements/` dan masih dipantau Dependabot.
