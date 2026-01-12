REM Created: 2026-01-12
@echo off
title Handwritten Digit Recognition - Web Server
cd /d "%~dp0"
echo Starting web server...
echo Open http://localhost:5000 in your browser
echo.
python app.py
pause
