@echo off
cd /d "%~dp0"
if not exist "speech.venv\Scripts\python.exe" (
    echo Could not find speech.venv. Activate your environment or edit this file.
    pause
    exit /b 1
)
"speech.venv\Scripts\python.exe" -m streamlit run app_demo.py
pause
