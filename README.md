# CTranslate2 ROCm Build for RDNA 1 (gfx1010 + gfx1012)

CTranslate2 v4.7.1 built from source with ROCm/HIP on Windows, targeting AMD RDNA 1 GPUs:
- **gfx1010** (Navi 10): RX 5700 XT, RX 5700, RX 5600 XT — verified by the maintainer with HIP SDK 6.2.
- **gfx1012** (Navi 14): RX 5500 XT, PRO W5500 — verified with HIP SDK 6.4 (float32 / float16 / int8_float16 / int8 / bfloat16 GPU compute + beam search).

The official CTranslate2 ROCm wheel targets ROCm 7 / gfx1030+ (RDNA 2+). RDNA 1 needs ROCm 6.x, matching rocBLAS kernels, and source patches to work.

## Quick start

1. Install [HIP SDK 6.2 or 6.4](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) (full install, including **HIP Runtime Compiler**)
2. On HIP SDK 6.2, replace stock rocBLAS with the [community gfx1010 build](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU/releases/tag/v0.6.2.4) (see [instructions](#2-community-rocblas-with-gfx1010-tensile-kernels)). **HIP SDK 6.4's stock `rocblas.dll` already ships both gfx1010 and gfx1012 Tensile kernels**, so this step is not needed on 6.4.
3. Install the wheel from [releases](https://github.com/PinW/ctranslate2-rocm-rdna1/releases/latest):
```
pip install "ctranslate2-4.7.1+rocm62.gfx1010.gfx1012-cp313-cp313-win_amd64.whl" --force-reinstall --no-deps
```

> Note: older `ctranslate2-4.7.1+rocm62.gfx1010-*.whl` wheels contain **only gfx1010 code objects** and fail on RX 5500 XT with `hipErrorInvalidDeviceFunction: invalid device function` on every GPU compute kernel. Use a `gfx1010.gfx1012` wheel on Navi 14.

## Building from source

### 1. HIP SDK 6.2 or 6.4

Install **HIP SDK 6.2.x or 6.4.x** (NOT 7.x). The Adrenalin gaming driver ships ROCm 6 runtime DLLs, so the SDK version must match. HIP SDK 7 will see zero devices on RDNA 1.

During installation, select the **full install** -- you need both:
- **HIP Runtime** -- `amdhip64.dll`, device management, kernel launch
- **HIP Runtime Compiler** -- includes `amd_comgr.dll` (Code Object Manager), required for GPU initialization. Without it you get a misleading "no ROCm-capable device" error even though the GPU is present.

The installer sets `HIP_PATH` as a system environment variable. The wheel's `__init__.py` reads this to locate the ROCm DLLs at runtime.

### 2. Community rocBLAS with gfx1010 Tensile kernels

The stock rocBLAS in HIP SDK 6.2 has no gfx1010 kernels. Download community-built ones from [likelovewant/ROCmLibs](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU/releases/tag/v0.6.2.4) (v0.6.2.4). A copy of the archive is included in `community-rocblas-gfx1010/`.

Extract and replace `rocblas.dll` + `library/` in `C:\Program Files\AMD\ROCm\6.2\bin\rocblas\`.

### 3. MSVC Build Tools

ROCm's clang compiler on Windows delegates linking to MSVC. Install **Build Tools for Visual Studio 2022 or later** with the **"Desktop development with C++"** workload. The components needed:
- **MSVC Build Tools for x64/x86 (Latest)** -- compiler, linker, runtime libs (`msvcrt.lib`, `oldnames.lib`)
- **MSVC v143 (VS 2022) toolchain** -- also check this in the installer. MSVC 2026 (v14.50) STL headers use `__builtin_verbose_trap` which ROCm's Clang 19.0.0 doesn't support. The build scripts work around this, but having v143 installed is a safety net.
- **Windows SDK** -- system headers and libs

### 4. Other tools

| Tool | Version used | Install |
|------|-------------|---------|
| CMake | 4.2+ | `pip install cmake` |
| Ninja | 1.13+ | `pip install ninja` |
| Python | 3.13 | Target runtime for the wheel |
| pybind11 | 3.0+ | `pip install pybind11` (installed by build script) |

### 5. Build

Run in order:

1. `build_onednn.bat` -- build oneDNN 3.1.1 static lib (run once, output goes to `onednn-install/`)
2. `configure.bat` -- CMake configure (deletes previous build dir)
3. `build.bat` -- compile (10-30 min)
4. `install_and_wheel.bat` -- package into Python wheel

All scripts auto-detect `HIP_PATH`, Visual Studio (via `vswhere`), and the repository root (`%~dp0`). No hardcoded user paths. To target a different RDNA 1 GPU architecture, set `CT2_HIP_ARCH` before running `configure.bat` (default: `gfx1010;gfx1012`), e.g.:
```
set CT2_HIP_ARCH=gfx1010
```

Install the wheel:
```
pip install CTranslate2\python\dist\ctranslate2-4.7.1+rocm62.gfx1010.gfx1012-cp313-cp313-win_amd64.whl --force-reinstall --no-deps
```

The wheel reads the `HIP_PATH` environment variable (set by the HIP SDK installer) to locate ROCm DLLs at runtime. No manual DLL path setup needed.

### 6. Verifying a build on real hardware

`tests/smoke_test.py` (with `make_synthetic_whisper.py`) generates a tiny synthetic Whisper model on the fly and compares CPU reference encoder output against GPU output for float32 / float16 / int8_float16 / int8 / bfloat16, plus `beam_size=1` and `beam_size=5` generation. It requires no external model download:
```
python tests/make_synthetic_whisper.py
python tests/smoke_test.py
```
Device enumeration alone is not a sufficient check: a gfx1010-only wheel reports 1 device and all compute types on RX 5500 XT, but fails on the first GPU kernel launch.

## What's in this repo

### `CTranslate2/` -- Patched source tree

CTranslate2 v4.7.1 patched for ROCm 6.x / RDNA 1:

| Patched File | What Changed |
|--------------|-------------|
| `src/cuda/primitives.cu` | Use hipBLAS v2 API (`hipblasGemmEx_v2`) with `hipblasComputeType_t` and `hipDataType` for correct float16/float32 GEMM dispatch |
| `src/cuda/helpers.h` | `__syncwarp(mask)` defined as no-op (RDNA 1 wavefronts are lockstep; mapping to `__syncthreads()` causes a barrier race in `block_reduce()` since the GPU's `s_barrier` counts all wavefront arrivals regardless of code location) |
| `src/ops/matmul.cc` | Include both tensor shapes and transpose flags in the k-dimension mismatch error (helps diagnose attention/linear layout issues) |
| `python/ctranslate2/__init__.py` | Add `HIP_PATH` env var lookup to DLL search path for ROCm runtime DLLs |
| `python/ctranslate2/version.py` | Version marked as `4.7.1+rocm62.gfx1010.gfx1012` to distinguish from upstream and gfx1010-only builds |
| `python/setup.py` | PyPI classifier updated from NVIDIA CUDA 12.4 to ROCm/HIP |

Build outputs: `build/install/bin/ctranslate2.dll` (compiled library), `python/dist/*.whl` (Python wheel)

### `community-rocblas-gfx1010/` -- Community rocBLAS

7z archive from [likelovewant/ROCmLibs](https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU/releases/tag/v0.6.2.4) (v0.6.2.4) containing `rocblas.dll` + Tensile kernel library for gfx1010. Replaces the stock files in `C:\Program Files\AMD\ROCm\6.2\bin\rocblas\`.

### `onednn-3.1.1.tar.gz` -- oneDNN source

Source archive for [oneDNN 3.1.1](https://github.com/oneapi-src/oneDNN/releases/tag/v3.1.1). Built into a static library linked into ctranslate2.dll, providing multi-threaded CPU GEMM support (int8, float32) via Intel OpenMP.

### `tests/` -- Debug scripts

Test scripts (.py, .hip) from GPU debugging investigation. Not needed for normal use.

## Tested with

| Configuration | Maintainer setup | gfx1012 contributor setup |
|---|---|---|
| GPU | AMD RX 5700 XT (`gfx1010`, RDNA 1) | AMD RX 5500 XT 8GB (`gfx1012:xnack-`, RDNA 1) |
| OS | Windows 11 | Windows 10 Pro 22H2 (build 19045.3570) |
| HIP SDK | 6.2 | 6.4 (driver 32.0.21045.1000) |
| Compiler | ROCm Clang 19.0.0 | ROCm Clang (HIP SDK 6.4) |
| MSVC | Build Tools 2026 (v14.50) | Build Tools 2022 (v143) |
| Python | 3.13.5 | 3.13.14 |
| rocBLAS | Community likelovewant/ROCmLibs v0.6.2.4 | HIP SDK 6.4 stock `rocblas.dll` (includes gfx1010 + gfx1012 kernels) |

gfx1012 verification on the synthetic Whisper smoke test: float32 / float16 / int8_float16 / int8 / bfloat16 all pass with CPU-vs-GPU encoder correlation `1.00000` (max abs error `0.0000`–`0.0008`), and `beam_size=1` / `beam_size=5` generation succeeds.

Known limitation: on Windows/HIP, destroying the CPU model instance at interpreter shutdown can hang the process (inference results are unaffected); `tests/smoke_test.py` works around this at exit.
