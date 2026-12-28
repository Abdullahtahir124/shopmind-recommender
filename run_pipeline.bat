@echo off
title ShopMind pipeline
cd /d "%~dp0"
call find_python.bat
if not defined PY ( echo Python not found - run setup.bat first. & pause & exit /b 1 )
if not exist "data\raw" mkdir "data\raw"
rem use the files from the parent Project folder if they are there
if not exist "data\raw\Video_Games.csv.gz" if exist "..\Video_Games.csv.gz" copy "..\Video_Games.csv.gz" "data\raw\" >nul
if not exist "data\raw\meta_Video_Games.jsonl.gz" if exist "..\meta_Video_Games.jsonl.gz" copy "..\meta_Video_Games.jsonl.gz" "data\raw\" >nul
"%PY%" -m recsys.pipeline --review-file data\raw\Video_Games.csv.gz --meta-file data\raw\meta_Video_Games.jsonl.gz
pause
