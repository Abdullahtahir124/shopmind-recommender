@echo off
title ShopMind setup
cd /d "%~dp0"
call find_python.bat
if not defined PY (
  echo No Python with pip was found. Open "Anaconda Prompt", go to this folder and run:
echo     python -m pip install -r requirements.txt
echo Then run setup.bat again.
  pause & exit /b 1
)
echo [1/2] Installing Python packages with %PY% ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 ( echo Python package install failed. & pause & exit /b 1 )

where npm >nul 2>nul
if errorlevel 1 (
  echo.
  echo Node.js was not found. Install the LTS version from https://nodejs.org
  echo then run setup.bat again.
  pause & exit /b 1
)
echo [2/2] Installing website packages ...
cd frontend
call npm install
if errorlevel 1 ( echo npm install failed. & pause & exit /b 1 )
cd ..
echo.
echo Setup finished. Double-click start.bat to open ShopMind.
pause
