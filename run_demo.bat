@echo off
setlocal
cd /d "%~dp0"
title Automated Defect Detection - Smart Holographic Demo

echo ============================================================
echo   Automated Defect Detection - Smart Holographic Demo
echo ============================================================
echo.
echo This will fit the model only if needed, inspect one image,
echo and open the holographic viewer in your browser.
echo Press Ctrl+C in this window to stop the demo server.
echo.

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

"%PYTHON%" --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python was not found.
    echo Install Python 3.11, then follow the Setup Instructions in README.md
    echo to create the .venv environment and install the dependencies.
    echo.
    pause
    exit /b 1
)

"%PYTHON%" "scripts\run_demo.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%EXIT_CODE%"=="0" (
    echo The demo stopped with an error ^(exit code %EXIT_CODE%^).
    echo Read the message above, fix the problem, then double-click
    echo run_demo.bat again.
) else (
    echo Demo finished. You can close this window.
)
echo.
pause
exit /b %EXIT_CODE%
