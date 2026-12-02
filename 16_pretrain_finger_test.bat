@echo off
rem Ball-pretraining experiment, step 0: finger-only test of the current main model.
rem Builds the 540 test scenes once, grades models\main_seed0\model.pt (read only) and makes
rem short comparison videos. Steps already done are skipped; nothing existing is overwritten.
rem Results: pretrain_balls\finger_test\results\main_seed0\table.md and videos\
chcp 65001 >nul
cd /d %~dp0
call tools\find_python.bat
set PYTHONIOENCODING=utf-8
if not exist pretrain_balls\finger_test\scenes.npz (
  "%PY%" pretrain_balls\finger_test_make.py || goto :fail
)
if not exist pretrain_balls\finger_test\results\main_seed0\table.md (
  "%PY%" pretrain_balls\finger_test_score.py --model models\main_seed0\model.pt --name main_seed0 || goto :fail
  "%PY%" pretrain_balls\finger_test_render.py --name main_seed0 || goto :fail
) else (
  type pretrain_balls\finger_test\results\main_seed0\table.md
)
start "" pretrain_balls\finger_test\results\main_seed0\videos
pause
exit /b 0
:fail
echo Something went wrong - see the messages above.
pause
exit /b 1
