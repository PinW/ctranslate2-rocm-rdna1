@echo off
REM ---------------------------------------------------------------------------
REM Shared environment setup for building CTranslate2 with ROCm/HIP on Windows.
REM Detects Visual Studio, HIP SDK and repository paths automatically.
REM Call this from other build scripts; variables persist in the caller scope.
REM Override CT2_HIP_ARCH to change the target GPU architectures, e.g.:
REM     set CT2_HIP_ARCH=gfx1010
REM ---------------------------------------------------------------------------
if not defined REPO_ROOT set "REPO_ROOT=%~dp0"
if "%REPO_ROOT:~-1%"=="\" set "REPO_ROOT=%REPO_ROOT:~0,-1%"

REM --- HIP SDK ---------------------------------------------------------------
if not defined HIP_PATH (
    for %%v in (6.4 6.2) do (
        if exist "%ProgramFiles%\AMD\ROCm\%%v\bin\amdhip64_6.dll" set "HIP_PATH=%ProgramFiles%\AMD\ROCm\%%v\"
    )
)
if not defined HIP_PATH (
    echo [ERROR] HIP_PATH is not set and no HIP SDK was found in "%ProgramFiles%\AMD\ROCm".
    echo         Install HIP SDK 6.2.x or 6.4.x with the FULL install option.
    exit /b 1
)
if "%HIP_PATH:~-1%"=="\" set "HIP_PATH=%HIP_PATH:~0,-1%"
if not exist "%HIP_PATH%\bin\clang++.exe" (
    echo [ERROR] HIP Runtime Compiler not found in "%HIP_PATH%\bin".
    echo         Reinstall the HIP SDK and select the "HIP Runtime Compiler" component.
    exit /b 1
)
set "ROCM=%HIP_PATH%"
set "ROCM_PATH=%HIP_PATH%"
set "HIP_PLATFORM=amd"
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\amdgcn\bitcode"
set "PATH=%HIP_PATH%\bin;%PATH%"

REM Target GPU architectures. gfx1010 = Navi 10 (RX 5700/5700 XT/5600 XT),
REM gfx1012 = Navi 14 (RX 5500 XT / PRO W5500). Semicolon-separated list.
if not defined CT2_HIP_ARCH set "CT2_HIP_ARCH=gfx1010;gfx1012"

REM --- Visual Studio / MSVC linking tools ------------------------------------
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [ERROR] vswhere.exe not found. Install Build Tools for Visual Studio 2022+
    echo         with the "Desktop development with C++" workload.
    exit /b 1
)
if not defined VS_INSTALL_PATH (
    for /f "usebackq delims=" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_INSTALL_PATH=%%i"
)
if not defined VS_INSTALL_PATH (
    echo [ERROR] No Visual Studio installation with C++ tools was found by vswhere.
    exit /b 1
)
set "VCVARS=%VS_INSTALL_PATH%\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
    echo [ERROR] vcvars64.bat not found at "%VCVARS%".
    exit /b 1
)
call "%VCVARS%" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Failed to initialize the MSVC environment via vcvars64.bat.
    exit /b 1
)

REM Make sure CMake/Ninja shipped with Visual Studio are reachable.
if not exist "%VS_INSTALL_PATH%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" (
    echo [ERROR] CMake shipped with Visual Studio was not found. Install the
    echo         "C++ CMake tools for Windows" component, or add CMake to PATH.
    exit /b 1
)
set "PATH=%VS_INSTALL_PATH%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;%VS_INSTALL_PATH%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

REM --- oneDNN install prefix ---------------------------------------------------
if not defined ONEDNN_ROOT set "ONEDNN_ROOT=%REPO_ROOT%\onednn-install"

echo [env] REPO_ROOT    = %REPO_ROOT%
echo [env] HIP_PATH     = %HIP_PATH%
echo [env] HIP archs    = %CT2_HIP_ARCH%
echo [env] VS install   = %VS_INSTALL_PATH%
echo [env] ONEDNN_ROOT  = %ONEDNN_ROOT%
exit /b 0
