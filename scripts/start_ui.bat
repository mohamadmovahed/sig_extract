@echo off
setlocal
cd /d "%~dp0"
echo Starting sig_extract Web UI on port 8080...
echo Open http://127.0.0.1:8080 locally or http://^<server-ip^>:8080 from another PC.
echo.
"%~dp0sig_extract.exe" --ui --host 0.0.0.0 --port 8080
pause
