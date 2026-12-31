@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ARTPIPE_LAUNCHER_PYTHON="
if defined ARTPIPE_PYTHON (
    "%ARTPIPE_PYTHON%" -I -B -S -c "import sys; sys.exit(sys.version_info < (3, 11, 4))" >nul 2>&1
    if not errorlevel 1 goto override
)
set "ARTPIPE_PYTHON="
set "ARTPIPE_POWERSHELL=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
for /f "usebackq delims=" %%P in (`""%ARTPIPE_POWERSHELL%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\artpipe\bootstrap_python.ps1""`) do set "ARTPIPE_LAUNCHER_PYTHON=%%P"
if defined ARTPIPE_LAUNCHER_PYTHON goto run
if /i "%~1"=="setup" if /i "%~2"=="--guided" if "%~3"=="" goto bootstrap
echo art: Python 3.11.4 or newer was not found. Set ARTPIPE_PYTHON. 1>&2
exit /b 1

:bootstrap
"%ARTPIPE_POWERSHELL%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\artpipe\bootstrap_python.ps1" -Bootstrap
if errorlevel 1 exit /b %errorlevel%
for /f "usebackq delims=" %%P in (`""%ARTPIPE_POWERSHELL%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\artpipe\bootstrap_python.ps1""`) do set "ARTPIPE_LAUNCHER_PYTHON=%%P"
if not defined ARTPIPE_LAUNCHER_PYTHON exit /b 1
goto run

:override
set "ARTPIPE_LAUNCHER_PYTHON=%ARTPIPE_PYTHON%"

:run
"%ARTPIPE_LAUNCHER_PYTHON%" -X utf8 "%~dp0art.py" %*
exit /b %errorlevel%
