@echo off
rem One-click start for Windows: sets up Python dependencies on first run, then opens the app.
setlocal
cd /d "%~dp0"
title Object Detection and Tracking

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating a Python virtual environment in .venv ...
  where py >nul 2>nul
  if not errorlevel 1 (
    py -3 -m venv .venv
  ) else (
    python -m venv .venv
  )
  if not exist ".venv\Scripts\python.exe" goto :nopython
)

".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info < (3, 10))"
if errorlevel 1 (
  echo Python 3.10 or newer is required. Delete the .venv folder, install a newer Python and run this again.
  pause
  exit /b 1
)

rem (Re)install dependencies on first run or when requirements.txt has changed.
fc /b requirements.txt ".venv\requirements.installed" >nul 2>nul
if errorlevel 1 (
  echo [setup] Installing dependencies. The first run takes a few minutes ...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto :fail
  copy /y requirements.txt ".venv\requirements.installed" >nul
)

".venv\Scripts\python.exe" -m odt %*
exit /b %errorlevel%

:nopython
echo.
echo Python was not found. Install Python 3.10+ from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" in the installer), then run start.bat again.
pause
exit /b 1

:fail
echo.
echo Installing dependencies failed - see the messages above.
pause
exit /b 1
