@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "ENVDIR=%USERPROFILE%\miniforge3\envs\claude-voice"
if exist "%ENVDIR%\python.exe" goto found
call conda activate claude-voice 2>nul
for /f "delims=" %%i in ('python -c "import sys,os;print(os.path.dirname(sys.executable))"') do set "ENVDIR=%%i"
:found
echo 唤醒词测试：对着麦克风说 Hey Claude，看能不能检测到。
"%ENVDIR%\python.exe" wakeword.py
pause
