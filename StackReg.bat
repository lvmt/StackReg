@echo off
setlocal
cd /d "%~dp0"
rem Source checkout launcher. Installed users launch StackReg from the Start menu.
set "STACKREG_PYTHON=python"
if exist ".venv\Scripts\python.exe" (
    set "STACKREG_PYTHON=%~dp0.venv\Scripts\python.exe"
    goto run
)
if defined VIRTUAL_ENV goto run
if defined CONDA_PREFIX if /i not "%CONDA_DEFAULT_ENV%"=="base" goto run
rem Preserve the original local Conda setup when its base interpreter is on PATH.
for /f "delims=" %%I in ('where python.exe 2^>nul') do (
    if exist "%%~dpIenvs\st\python.exe" (
        set "STACKREG_PYTHON=%%~dpIenvs\st\python.exe"
        set "PATH=%%~dpIenvs\st;%%~dpIenvs\st\Library\bin;%%~dpIenvs\st\Scripts;%PATH%"
        goto run
    )
)
:run
"%STACKREG_PYTHON%" -m stackreg %*
set "STACKREG_EXIT=%ERRORLEVEL%"
if not "%STACKREG_EXIT%"=="0" pause
exit /b %STACKREG_EXIT%
