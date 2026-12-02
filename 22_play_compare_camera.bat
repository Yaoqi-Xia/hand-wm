@echo off
rem Split screen: your real hand (webcam) drives main model | fix 1 | fix 2 side by side.
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
"%PY%" improve_blocks\play_compare.py --camera
pause
