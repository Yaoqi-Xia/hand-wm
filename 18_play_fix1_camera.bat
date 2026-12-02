@echo off
rem Play in the learned world with the "fix 1" model (webcam). The original model is untouched.
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
"%PY%" scripts\play_wm.py --camera --predictor model:improve_blocks\runs\train_20261128_145545_fix1\model.pt
pause
