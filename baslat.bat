@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8000"
python -m uvicorn api:app --port 8000
pause
