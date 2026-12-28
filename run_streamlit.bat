@echo off
title ShopMind (Streamlit)
cd /d "%~dp0"
call find_python.bat
if not defined PY ( echo Python not found - run setup.bat first. & pause & exit /b 1 )
"%PY%" -m pip show streamlit >nul 2>nul || "%PY%" -m pip install -r requirements.txt
"%PY%" -m streamlit run streamlit_app.py
pause
