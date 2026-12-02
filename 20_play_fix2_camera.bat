@echo off
rem Play in the learned world with the "fix 2" model (webcam). The original model is untouched.
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
"%PY%" improve_blocks\play_any.py --camera --predictor model:improve_blocks\runs\train_20261129_124749_fix2\model.pt
pause
