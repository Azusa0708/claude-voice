@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ENVDIR=%USERPROFILE%\miniforge3\envs\claude-voice"
if exist "%ENVDIR%\python.exe" goto found
call conda activate claude-voice 2>nul
for /f "delims=" %%i in ('python -c "import sys,os;print(os.path.dirname(sys.executable))"') do set "ENVDIR=%%i"
:found
"%ENVDIR%\python.exe" voice_claude.py --debug
pause
