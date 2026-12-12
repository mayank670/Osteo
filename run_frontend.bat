@echo off
rem Runs the web demo (frontend/) locally at http://localhost:8000. Close this window to stop it.
cd /d "%~dp0frontend"
start "" /b python -m http.server 8000 --bind 127.0.0.1
timeout /t 2 >nul
start "" http://localhost:8000/
echo Demo running at http://localhost:8000/  -  close this window to stop it.
pause >nul
