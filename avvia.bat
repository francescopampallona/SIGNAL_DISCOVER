@echo off
setlocal
cd /d "%~dp0"
set "SD_PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "SD_PYTHON=%~dp0.venv\Scripts\python.exe"

"%SD_PYTHON%" -c "import sys; assert sys.version_info >= (3, 9); import tkinter, numpy, scipy, matplotlib, sounddevice; from PIL import Image, ImageTk" >nul 2>&1
if errorlevel 1 goto setup_needed

"%SD_PYTHON%" -m signal_discover %*
if errorlevel 1 goto app_failed
exit /b 0

:setup_needed
echo.
echo Python 3.9 o superiore, Tkinter o le dipendenze non sono disponibili.
echo Apri un terminale in questa cartella ed esegui:
echo.
echo   python -m venv .venv
echo   .venv\Scripts\python -m pip install -r requirements.txt
echo.
echo Poi riapri avvia.bat. Consulta README.md per gli strumenti HackRF.
pause
exit /b 1

:app_failed
echo.
echo Signal Discover si e' chiuso con un errore. Leggi il messaggio sopra.
pause
exit /b 1
