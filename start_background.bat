@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ENVDIR=%USERPROFILE%\miniforge3\envs\claude-voice"
if exist "%ENVDIR%\python.exe" goto found
call conda activate claude-voice 2>nul
for /f "delims=" %%i in ('python -c "import sys,os;print(os.path.dirname(sys.executable))"') do set "ENVDIR=%%i"
:found
start "" "%ENVDIR%\pythonw.exe" voice_claude.py
echo 已在后台启动，看任务栏右下角的麦克风图标。
timeout /t 3 >nul
