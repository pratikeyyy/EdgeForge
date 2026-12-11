@echo off
setlocal
cd /d "%~dp0"
echo EdgeForge CPU benchmark. First run requires internet and Python 3.12.
if exist ".venv\Scripts\python.exe" goto ready
py -3.12 -m venv .venv
if errorlevel 1 goto failed
:ready
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
"%PY%" -m pip install -e ".[cpu,demo]"
if errorlevel 1 goto failed
set "DEST=runs\local-%RANDOM%-%RANDOM%"
"%PY%" -m edgeforge demo --out "%DEST%" --iterations 2000
if errorlevel 1 goto failed
start "" "%DEST%\index.html"
echo Finished. See %DEST%
pause
exit /b 0
:failed
echo Setup or benchmark failed. See README.md and the error above.
pause
exit /b 1
