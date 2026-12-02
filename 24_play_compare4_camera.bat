@echo off
rem Split screen x4: your real hand (webcam) drives main model | fix 1 | fix 2 | fix 3.
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
"%PY%" improve_blocks\play_compare.py --camera --models main,fix1,fix2,fix3
pause
