@echo off
REM One-shot setup script for Windows.
REM Creates .venv, installs runtime requirements, downloads ONNX models.

setlocal
cd /d "%~dp0\.."

echo ==^> Creating .venv (Python 3.11+)
python -m venv .venv
if errorlevel 1 (echo Failed to create venv. & exit /b 1)

call .venv\Scripts\activate.bat

echo ==^> Installing runtime dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (echo Failed to install requirements. & exit /b 1)

echo ==^> Downloading ONNX models (~1.5 GB)
python scripts\download_models.py

echo.
echo Setup complete.
echo To activate the venv:   .venv\Scripts\activate
echo See docs\USAGE.md for what to do next.

endlocal
