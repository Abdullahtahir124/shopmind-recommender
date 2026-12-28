@echo off
rem Picks the first Python that has pip. Anaconda / python.org installs come first,
rem because other tools (e.g. MSYS2) can put a Python without pip on PATH.
set "PY="
for %%P in (
  "D:\Anaconda\python.exe"
  "D:\Anaconda3\python.exe"
  "%USERPROFILE%\anaconda3\python.exe"
  "%LOCALAPPDATA%\anaconda3\python.exe"
  "%ProgramData%\anaconda3\python.exe"
  "%USERPROFILE%\miniconda3\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
  "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
) do (
  if not defined PY if exist "%%~P" (
    "%%~P" -m pip --version >nul 2>nul && set "PY=%%~P"
  )
)
if not defined PY (
  where py >nul 2>nul && py -3 -m pip --version >nul 2>nul && set "PY=py"
)
if not defined PY (
  for /f "delims=" %%W in ('where python 2^>nul') do (
    if not defined PY "%%W" -m pip --version >nul 2>nul && set "PY=%%W"
  )
)
if defined PY echo Using Python: %PY%
