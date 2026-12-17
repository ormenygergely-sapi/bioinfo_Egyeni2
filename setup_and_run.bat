@echo off
setlocal
cd /d "%~dp0"
title P-VL telepites es inditas

echo === P-VL: Python ellenorzese ===
set "PY="
if exist ".venv\Scripts\python.exe" goto venv_ready

where py >nul 2>nul && (py -3 -c "import sys" >nul 2>nul && set "PY=py -3")
if not defined PY (
  where python >nul 2>nul && (python -c "import sys; assert sys.version_info>=(3,9)" >nul 2>nul && set "PY=python")
)
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"

if not defined PY (
  echo Nincs Python - Python 3.12 telepitese winget-tel ...
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
  ) else (
    echo.
    echo HIBA: a Pythont nem sikerult automatikusan telepiteni.
    echo Telepitsd innen: https://www.python.org/downloads/ majd futtasd ujra ezt a fajlt.
    pause
    exit /b 1
  )
)

echo === Virtualis kornyezet letrehozasa (.venv) ===
"%PY%" -m venv .venv 2>nul || %PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" (
  echo HIBA: nem sikerult letrehozni a virtualis kornyezetet.
  pause
  exit /b 1
)

:venv_ready
echo === Csomagok telepitese ===
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo HIBA: a csomagok telepitese nem sikerult.
  pause
  exit /b 1
)

echo === Jupyter inditasa ===
".venv\Scripts\python.exe" -m jupyter notebook VL_genkivalasztas.ipynb
pause
