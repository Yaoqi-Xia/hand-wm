@echo off
rem Split screen x4: one hand (keyboard / mouse) drives main model | fix 1 | fix 2 | fix 3.
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
"%PY%" improve_blocks\play_compare.py --models main,fix1,fix2,fix3
pause
