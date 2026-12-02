@echo off
cd /d %~dp0..
"D:\anaconda\envs\handwm\python.exe" improve_blocks\train_fix.py --arch rel3 --still-weight 5 --tag fix3 > improve_blocks\train_fix3_console.txt 2>&1
