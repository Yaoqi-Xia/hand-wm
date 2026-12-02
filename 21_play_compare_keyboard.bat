@echo off
rem Split screen: one hand (keyboard / mouse) drives main model | fix 1 | fix 2 side by side.
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
"%PY%" improve_blocks\play_compare.py
pause
