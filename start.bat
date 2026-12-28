@echo off
title ShopMind
cd /d "%~dp0"
call find_python.bat
if not defined PY ( echo Python not found - run setup.bat first. & pause & exit /b 1 )
if not exist "frontend\node_modules" ( echo Website packages missing - run setup.bat first. & pause & exit /b 1 )
if not exist "artifacts\items.json" ( echo No results yet - run:  "%PY%" -m recsys.pipeline & pause & exit /b 1 )
start "ShopMind API (keep open)" cmd /k ""%PY%" -m uvicorn backend.main:app --port 8000"
start "ShopMind website (keep open)" cmd /k "cd frontend && npm run dev"
echo Starting... the browser opens in a few seconds.
timeout /t 12 >nul
start "" http://localhost:3000
