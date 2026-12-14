@echo off
chcp 65001 >nul
cd /d "%~dp0"
call conda activate claude-voice 2>nul
python voice_claude.py
pause
