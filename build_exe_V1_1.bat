@echo off
cd /d "%~dp0"
set PROF=%1
if "%PROF%"=="" set PROF=lite
echo Building MotionTuning Beta V.1.1 (Profile: %PROF%)...
taskkill /F /IM "MotionTuning Beta V.1.1.exe" >nul 2>&1
taskkill /F /IM MotionTuning.exe >nul 2>&1
powershell -ExecutionPolicy Bypass -File "%~dp0build_exe_V1_1.ps1" -Profile %PROF% %2 %3
if errorlevel 1 (
    echo [ERROR] Build failed.
    pause
    exit /b 1
)
echo [OK] Build finished.
pause
