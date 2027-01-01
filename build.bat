@echo off
REM Compile CTranslate2 (run configure.bat first). Takes 10-30+ minutes.
call "%~dp0env_setup.bat" || exit /b 1

cd /d "%REPO_ROOT%\CTranslate2"
cmake --build build --config Release -j || exit /b 1
echo [OK] Build finished
