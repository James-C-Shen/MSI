@echo off
setlocal
cd /d "%~dp0"

if not defined PYTHON set "PYTHON=py -3"
if not defined VENV set "VENV=.venv"

%PYTHON% -m venv "%VENV%" || exit /b 1
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
"%VENV%\Scripts\python.exe" -m pip install -e ".[dev,models,api]" || exit /b 1

echo Installed TE-MSI in %CD%\%VENV%
endlocal
