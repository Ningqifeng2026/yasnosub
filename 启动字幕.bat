@echo off
rem Live Subtitle launcher -- ASCII only, CRLF required
rem All logic and settings live in run_live.ps1
chcp 65001 >nul
cd /d "%~dp0"
start "" powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_live.ps1"
exit
