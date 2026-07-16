@echo off
setlocal
cd /d "%~dp0\.."
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_DATASETS_OFFLINE=1
set WANDB_DISABLED=true

python -m compileall -q te_msi scripts tests || exit /b 1
python -m pytest -q -m "not integration" %* || exit /b 1
endlocal

