"""Build script that compiles Token_SIAP's C++17 SIMD core into a tiny shared library."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).resolve().parent

CORE_SOURCES = [
    "src/arena.cpp",
    "src/flat_vocab.cpp",
    "src/bpe_engine.cpp",
    "src/pre_tokenizer.cpp",
    "src/tokenizer_v2.cpp",
    "src/simd_dispatch.cpp",
    "src/simd_scalar.cpp",
    "src/c_api.cpp",
]
AVX2_SOURCE = "src/simd_avx2.cpp"


def _library_filename() -> str:
    if sys.platform == "win32":
        return "_token_siap.dll"
    if sys.platform == "darwin":
        return "lib_token_siap.dylib"
    return "lib_token_siap.so"


def _run(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def _find_gnu_cxx() -> str | None:
    for candidate in (os.environ.get("CXX"), "g++", "clang++"):
        if candidate and shutil.which(candidate):
            return candidate
    return None


def _build_with_gnu(cxx: str, build_temp: Path, out_lib: Path) -> None:
    obj_ext = ".o"
    base_flags = ["-std=c++17", "-O3", "-Iinclude", "-DTOKEN_SIAP_BUILD_DLL"]
    if sys.platform != "win32":
        base_flags += ["-fPIC", "-fvisibility=hidden"]

    objs: list[str] = []

    for rel in CORE_SOURCES:
        obj = build_temp / (Path(rel).stem + obj_ext)
        _run([cxx, *base_flags, "-c", rel, "-o", str(obj)])
        objs.append(str(obj))

    avx_obj = build_temp / (Path(AVX2_SOURCE).stem + obj_ext)
    avx_flags = [*base_flags]
    if os.environ.get("TOKEN_SIAP_DISABLE_AVX2") != "1":
        avx_flags += ["-mavx2", "-mbmi2"]
    _run([cxx, *avx_flags, "-c", AVX2_SOURCE, "-o", str(avx_obj)])
    objs.append(str(avx_obj))

    if sys.platform == "win32":
        # Link libgcc/libstdc++/winpthread statically so the DLL has no MSYS2 runtime dependency.
        link_cmd = [
            cxx,
            "-shared",
            "-static",
            "-o",
            str(out_lib),
            *objs,
            "-s",
        ]
        try:
            _run(link_cmd)
        except subprocess.CalledProcessError:
            _run([cxx, "-shared", "-o", str(out_lib), *objs, "-static-libgcc", "-static-libstdc++", "-s"])
    elif sys.platform == "darwin":
        _run([cxx, "-dynamiclib", "-o", str(out_lib), *objs])
    else:
        _run([cxx, "-shared", "-o", str(out_lib), *objs, "-s"])


def _build_with_msvc(build_temp: Path, out_lib: Path) -> None:
    cl = shutil.which("cl")
    if not cl:
        raise RuntimeError("No C++ compiler found (need g++, clang++, or MSVC cl.exe)")

    base_flags = ["/nologo", "/std:c++17", "/O2", "/utf-8", "/EHsc", "/Iinclude", "/DTOKEN_SIAP_BUILD_DLL"]
    objs: list[str] = []

    for rel in CORE_SOURCES:
        obj = build_temp / (Path(rel).stem + ".obj")
        _run([cl, *base_flags, "/c", rel, f"/Fo{obj}"])
        objs.append(str(obj))

    avx_obj = build_temp / (Path(AVX2_SOURCE).stem + ".obj")
    avx_flags = [*base_flags]
    if os.environ.get("TOKEN_SIAP_DISABLE_AVX2") != "1":
        avx_flags.append("/arch:AVX2")
    _run([cl, *avx_flags, "/c", AVX2_SOURCE, f"/Fo{avx_obj}"])
    objs.append(str(avx_obj))

    _run([cl, "/nologo", "/LD", *objs, f"/Fe{out_lib}"])


class BuildNativeExt(build_ext):
    def build_extension(self, ext: Extension) -> None:
        lib_name = _library_filename()
        build_temp = Path(self.build_temp)
        build_temp.mkdir(parents=True, exist_ok=True)

        dest_dir = Path(self.build_lib) / "token_siap"
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_lib = dest_dir / lib_name

        cxx = _find_gnu_cxx()
        if cxx:
            _build_with_gnu(cxx, build_temp, out_lib)
        elif sys.platform == "win32":
            _build_with_msvc(build_temp, out_lib)
        else:
            raise RuntimeError("No C++ compiler found (need g++ or clang++)")

        if self.inplace:
            inplace_dir = ROOT / "token_siap"
            inplace_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out_lib, inplace_dir / lib_name)

        self._built_lib = str(out_lib)

    def get_outputs(self) -> list[str]:
        lib_name = _library_filename()
        outputs = [str(Path(self.build_lib) / "token_siap" / lib_name)]
        if self.inplace:
            outputs.append(str(ROOT / "token_siap" / lib_name))
        return outputs


setup(
    ext_modules=[Extension("token_siap._token_siap", sources=[])],
    cmdclass={"build_ext": BuildNativeExt},
)
