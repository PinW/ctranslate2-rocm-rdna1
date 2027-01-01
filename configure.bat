@echo off
REM Configure CTranslate2 with HIP for the GPU architectures in %CT2_HIP_ARCH%.
REM Deletes any previous build directory.
call "%~dp0env_setup.bat" || exit /b 1

set "HIP_PATH_FWD=%HIP_PATH:\=/%"
set "ONEDNN_ROOT_FWD=%ONEDNN_ROOT:\=/%"

REM Compile host and HIP code with the ROCm Clang toolchain.
set "CC=%HIP_PATH%\bin\clang.exe"
set "CXX=%HIP_PATH%\bin\clang++.exe"

cd /d "%REPO_ROOT%\CTranslate2"
if exist build rmdir /s /q build

REM Notes:
REM  - _MSVC_STL_DOOM_FUNCTION: MSVC 2026 (v14.50) STL headers use
REM    __builtin_verbose_trap which ROCm Clang 19 does not support; mapping it
REM    to __builtin_trap() keeps the build working on both MSVC 2022 and 2026.
REM  - OPENMP_RUNTIME=NONE keeps the CPU backend single-threaded; set to INTEL
REM    (requires the Intel OpenMP runtime: omp.h + libiomp5md) for multithreaded
REM    CPU inference.
cmake -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
  -S . -B build ^
  -DBUILD_CLI=OFF ^
  -DWITH_MKL=OFF ^
  -DWITH_DNNL=ON ^
  -DOPENMP_RUNTIME=NONE ^
  -DWITH_HIP=ON ^
  "-DCMAKE_HIP_ARCHITECTURES=%CT2_HIP_ARCH%" ^
  -DCMAKE_HIP_COMPILER="%HIP_PATH_FWD%/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="%HIP_PATH_FWD%" ^
  -DCMAKE_PREFIX_PATH="%HIP_PATH_FWD%;%ONEDNN_ROOT_FWD%" ^
  "-DCMAKE_HIP_FLAGS=-D_MSVC_STL_DOOM_FUNCTION(mesg)=__builtin_trap()" ^
  "-DCMAKE_CXX_FLAGS=-D_MSVC_STL_DOOM_FUNCTION(mesg)=__builtin_trap()" || exit /b 1

echo [OK] Configured for architectures: %CT2_HIP_ARCH%
