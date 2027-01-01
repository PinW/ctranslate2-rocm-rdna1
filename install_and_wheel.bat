@echo off
REM Install the built library and package it into a Python wheel.
REM Run from the Python environment that should receive the wheel (e.g. a venv).
call "%~dp0env_setup.bat" || exit /b 1

cd /d "%REPO_ROOT%\CTranslate2"

REM Install the built C++ library
cmake --install build --prefix build/install || exit /b 1

REM Copy DLL into the Python package so it gets bundled in the wheel
copy /y build\install\bin\ctranslate2.dll python\ctranslate2\ctranslate2.dll || exit /b 1

REM Build the Python wheel (requires pybind11 + setuptools in the active env)
set "CTRANSLATE2_ROOT=%REPO_ROOT%\CTranslate2\build\install"
cd python
pip wheel . --no-deps --no-build-isolation -w dist || exit /b 1
echo [OK] Wheel written to %REPO_ROOT%\CTranslate2\python\dist
