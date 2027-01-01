@echo off
REM Build oneDNN 3.1.1 as a static library into %ONEDNN_ROOT% (run once).
REM Uses the bundled onednn-3.1.1.tar.gz when the source tree is missing.
call "%~dp0env_setup.bat" || exit /b 1

if not exist "%REPO_ROOT%\oneDNN-3.1.1\CMakeLists.txt" (
    if exist "%REPO_ROOT%\onednn-3.1.1.tar.gz" (
        tar -xzf "%REPO_ROOT%\onednn-3.1.1.tar.gz" -C "%REPO_ROOT%"
    )
)
if not exist "%REPO_ROOT%\oneDNN-3.1.1\CMakeLists.txt" (
    echo [ERROR] oneDNN sources not found at "%REPO_ROOT%\oneDNN-3.1.1".
    exit /b 1
)

cd /d "%REPO_ROOT%\oneDNN-3.1.1"
if exist build rmdir /s /q build

cmake -GNinja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5 ^
  -DONEDNN_LIBRARY_TYPE=STATIC ^
  -DONEDNN_BUILD_EXAMPLES=OFF ^
  -DONEDNN_BUILD_TESTS=OFF ^
  -DONEDNN_ENABLE_WORKLOAD=INFERENCE ^
  "-DONEDNN_ENABLE_PRIMITIVE=CONVOLUTION;REORDER" ^
  -DONEDNN_BUILD_GRAPH=OFF ^
  -DDNNL_CPU_RUNTIME=SEQ ^
  -DCMAKE_INSTALL_PREFIX="%ONEDNN_ROOT%" ^
  -S . -B build || exit /b 1

cmake --build build --config Release -j || exit /b 1
cmake --install build || exit /b 1
echo [OK] oneDNN installed to %ONEDNN_ROOT%
