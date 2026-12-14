"""Inferensi TensorRT batch 1 lewat API Python ``tensorrt`` (paket apt python3-libnvinfer).

Di Jetson ONNX Runtime hanya punya CPUExecutionProvider, jadi model di GPU dijalankan dari
engine TensorRT (dibangun trtexec, satu masukan dan satu keluaran). Venv tidak punya pycuda
atau cuda-python; memori GPU diurus lewat beberapa fungsi cudart yang dipanggil dengan ctypes.

    m = MesinTrt("stgcn_fp16_b1.engine")
    y = m(x)  # x berbentuk persis self.bentuk_masuk
"""

from __future__ import annotations

import ctypes
import threading

import numpy as np

_H2D, _D2H = 1, 2  # cudaMemcpyKind


def _cudart():
    for nama in ("libcudart.so.13", "libcudart.so"):
        try:
            rt = ctypes.CDLL(nama)
            break
        except OSError:
            continue
    else:
        raise SystemExit("libcudart tidak ditemukan; pasang CUDA runtime dari JetPack.")
    p = ctypes.c_void_p
    rt.cudaMalloc.argtypes = [ctypes.POINTER(p), ctypes.c_size_t]
    rt.cudaFree.argtypes = [p]
    rt.cudaMemcpyAsync.argtypes = [p, p, ctypes.c_size_t, ctypes.c_int, p]
    rt.cudaStreamCreate.argtypes = [ctypes.POINTER(p)]
    rt.cudaStreamSynchronize.argtypes = [p]
    rt.cudaStreamDestroy.argtypes = [p]
    return rt


class MesinTrt:
    """Satu engine, satu konteks eksekusi, buffer GPU tetap; aman dipanggil dari thread mana pun."""

    def __init__(self, path: str):
        import tensorrt as trt

        self._rt = _cudart()
        self._log = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            self.engine = trt.Runtime(self._log).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise SystemExit(f"Engine {path} gagal dimuat (dibangun dengan TensorRT lain?).")
        self.ctx = self.engine.create_execution_context()
        nama = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        masuk = [n for n in nama if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        keluar = [n for n in nama if n not in masuk]
        if len(masuk) != 1 or len(keluar) != 1:
            raise ValueError(f"{path}: harus satu masukan dan satu keluaran, dapat {nama}")
        self.masuk, self.keluar = masuk[0], keluar[0]
        bentuk = tuple(self.engine.get_tensor_shape(self.masuk))
        if -1 in bentuk:  # profil dinamis: pakai bentuk maksimum (engine dibangun batch 1)
            bentuk = tuple(self.engine.get_tensor_profile_shape(self.masuk, 0)[2])
            self.ctx.set_input_shape(self.masuk, bentuk)
        self.bentuk_masuk = bentuk
        self.dtype_masuk = np.dtype(trt.nptype(self.engine.get_tensor_dtype(self.masuk)))
        self._y = np.empty(
            tuple(self.ctx.get_tensor_shape(self.keluar)),
            trt.nptype(self.engine.get_tensor_dtype(self.keluar)),
        )
        self._d_in = self._malloc(int(np.prod(bentuk)) * self.dtype_masuk.itemsize)
        self._d_out = self._malloc(self._y.nbytes)
        self.ctx.set_tensor_address(self.masuk, self._d_in.value)
        self.ctx.set_tensor_address(self.keluar, self._d_out.value)
        self._stream = ctypes.c_void_p()
        self._cek(self._rt.cudaStreamCreate(ctypes.byref(self._stream)), "cudaStreamCreate")
        self._kunci = threading.Lock()

    @staticmethod
    def _cek(kode: int, fungsi: str) -> None:
        if kode != 0:
            raise RuntimeError(f"{fungsi} gagal, cudaError {kode}")

    def _malloc(self, n: int) -> ctypes.c_void_p:
        d = ctypes.c_void_p()
        self._cek(self._rt.cudaMalloc(ctypes.byref(d), n), "cudaMalloc")
        return d

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(x, self.dtype_masuk)
        if x.shape != self.bentuk_masuk:
            raise ValueError(f"masukan {x.shape}, engine meminta {self.bentuk_masuk}")
        with self._kunci:
            s = self._stream
            self._cek(
                self._rt.cudaMemcpyAsync(self._d_in, x.ctypes.data, x.nbytes, _H2D, s),
                "cudaMemcpyAsync H2D",
            )
            if not self.ctx.execute_async_v3(s.value):
                raise RuntimeError("execute_async_v3 gagal")
            self._cek(
                self._rt.cudaMemcpyAsync(
                    self._y.ctypes.data, self._d_out, self._y.nbytes, _D2H, s
                ),
                "cudaMemcpyAsync D2H",
            )
            self._cek(self._rt.cudaStreamSynchronize(s), "cudaStreamSynchronize")
            return self._y.copy()

    def tutup(self) -> None:
        with self._kunci:
            if self._stream is not None:
                self._rt.cudaStreamDestroy(self._stream)
                self._rt.cudaFree(self._d_in)
                self._rt.cudaFree(self._d_out)
                self._stream = None
