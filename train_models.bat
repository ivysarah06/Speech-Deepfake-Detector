@echo off
cd /d "%~dp0"
"C:\Program Files\MATLAB\R2026a\bin\matlab.exe" -batch "run('train_models.m')"
pause
