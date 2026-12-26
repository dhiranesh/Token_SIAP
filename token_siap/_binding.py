"""Thin ctypes binding around the native Token_SIAP C API."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Union

PathLike = Union[str, os.PathLike[str]]


def _library_filename() -> str:
    if sys.platform == "win32":
        return "_token_siap.dll"
    if sys.platform == "darwin":
        return "lib_token_siap.dylib"
    return "lib_token_siap.so"


def _load_library() -> ctypes.CDLL:
    pkg_dir = Path(__file__).resolve().parent
    lib_path = pkg_dir / _library_filename()
    if not lib_path.exists():
        raise FileNotFoundError(
            f"Native library not found at {lib_path}. "
            "Reinstall the package (e.g. `pip install .`) to compile it."
        )

    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(pkg_dir))

    lib = ctypes.CDLL(str(lib_path))

    lib.ts_create.argtypes = []
    lib.ts_create.restype = ctypes.c_void_p

    lib.ts_destroy.argtypes = [ctypes.c_void_p]
    lib.ts_destroy.restype = None

    lib.ts_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.ts_load.restype = ctypes.c_int

    lib.ts_encode_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ts_encode_alloc.restype = ctypes.POINTER(ctypes.c_int32)

    lib.ts_free_ids.argtypes = [ctypes.POINTER(ctypes.c_int32)]
    lib.ts_free_ids.restype = None

    lib.ts_decode_alloc.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.ts_decode_alloc.restype = ctypes.c_void_p

    lib.ts_free_str.argtypes = [ctypes.c_void_p]
    lib.ts_free_str.restype = None

    lib.ts_add_special_token.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.c_int32,
    ]
    lib.ts_add_special_token.restype = None

    lib.ts_special_token_id.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.ts_special_token_id.restype = ctypes.c_int32

    lib.ts_vocab_size.argtypes = [ctypes.c_void_p]
    lib.ts_vocab_size.restype = ctypes.c_int32

    lib.ts_simd_backend.argtypes = [ctypes.c_void_p]
    lib.ts_simd_backend.restype = ctypes.c_char_p

    return lib


_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_library()
    return _LIB


class Tokenizer:
    """SIMD-accelerated Qwen3 BPE tokenizer.

    Thread-safe for concurrent ``encode()`` and ``decode()`` calls after ``load()``.
    The underlying C++ engine uses a thread-local arena per thread with no global locks.
    """

    def __init__(
        self,
        vocab_path: Optional[PathLike] = None,
        merges_path: Optional[PathLike] = None,
    ) -> None:
        self._lib = _get_lib()
        handle = self._lib.ts_create()
        if not handle:
            raise MemoryError("Failed to allocate native Token_SIAP tokenizer")
        self._handle: Optional[int] = handle

        if (vocab_path is None) != (merges_path is None):
            raise ValueError("Provide both vocab_path and merges_path, or neither")
        if vocab_path is not None and merges_path is not None:
            self.load(vocab_path, merges_path)

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("Tokenizer has been closed")
        return self._handle

    def load(self, vocab_path: PathLike, merges_path: PathLike) -> None:
        """Load ``vocab.json`` and ``merges.txt`` into the tokenizer."""
        handle = self._require_handle()
        vocab = Path(vocab_path)
        merges = Path(merges_path)
        if not vocab.is_file():
            raise FileNotFoundError(f"Vocabulary file not found: {vocab}")
        if not merges.is_file():
            raise FileNotFoundError(f"Merges file not found: {merges}")

        ok = self._lib.ts_load(
            handle,
            os.fsencode(str(vocab)),
            os.fsencode(str(merges)),
        )
        if not ok:
            raise RuntimeError(f"Failed to load tokenizer from {vocab} and {merges}")

    def encode(self, text: Union[str, bytes]) -> List[int]:
        """Encode UTF-8 text (or raw bytes) into a list of token IDs."""
        handle = self._require_handle()
        if isinstance(text, str):
            raw = text.encode("utf-8")
        elif isinstance(text, (bytes, bytearray, memoryview)):
            raw = bytes(text)
        else:
            raise TypeError(f"Expected str or bytes, got {type(text).__name__}")

        if not raw:
            return []

        out_len = ctypes.c_size_t(0)
        ptr = self._lib.ts_encode_alloc(handle, raw, len(raw), ctypes.byref(out_len))
        if not ptr:
            return []
        try:
            n = out_len.value
            return [ptr[i] for i in range(n)]
        finally:
            self._lib.ts_free_ids(ptr)

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """Decode token IDs back into exact raw bytes."""
        handle = self._require_handle()
        id_list = list(ids)
        if not id_list:
            return b""

        arr_type = ctypes.c_int32 * len(id_list)
        arr = arr_type(*id_list)
        out_len = ctypes.c_size_t(0)
        ptr = self._lib.ts_decode_alloc(handle, arr, len(id_list), ctypes.byref(out_len))
        if not ptr:
            raise MemoryError("Failed to decode token IDs")
        try:
            return ctypes.string_at(ptr, out_len.value)
        finally:
            self._lib.ts_free_str(ptr)

    def decode(self, ids: Iterable[int], errors: str = "replace") -> str:
        """Decode token IDs back into a UTF-8 string."""
        return self.decode_bytes(ids).decode("utf-8", errors=errors)

    def add_special_token(self, token: str, token_id: int) -> None:
        """Register an additional special token string and ID."""
        handle = self._require_handle()
        raw = token.encode("utf-8")
        self._lib.ts_add_special_token(handle, raw, len(raw), int(token_id))

    def special_token_id(self, token: str) -> int:
        """Return the ID of a registered special token, or -1 if absent."""
        handle = self._require_handle()
        raw = token.encode("utf-8")
        return int(self._lib.ts_special_token_id(handle, raw, len(raw)))

    @property
    def vocab_size(self) -> int:
        """Number of loaded vocabulary tokens."""
        return int(self._lib.ts_vocab_size(self._require_handle()))

    @property
    def simd_backend(self) -> str:
        """Active runtime SIMD backend (e.g. 'AVX2', 'scalar')."""
        raw = self._lib.ts_simd_backend(self._require_handle())
        return raw.decode("ascii", errors="replace") if raw else "unknown"

    def close(self) -> None:
        """Release native tokenizer resources."""
        if getattr(self, "_handle", None):
            self._lib.ts_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "Tokenizer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
