@echo off
setlocal DisableDelayedExpansion
set "server=%~dp0rwkv_lighting_cuda.exe"
if "%~1"=="--help" goto cli
if "%~1"=="--version" goto cli
if "%~1"=="-v" goto cli
if "%~1"=="" goto auto
if not exist "%~1" goto usage
rem Keep the caller's directory for relative model paths and forward all options.
"%server%" --vocab-path "%~dp0rwkv_vocab_v20230424.txt" --state-db-path "%~dp0rwkv_sessions.db" --model-path %*
goto done

:auto
set "model="
for %%F in ("%~dp0*.pth" "%~dp0*.rwkvq") do (
    if exist "%%~fF" if not exist "%%~fF\" (
        if defined model goto usage
        set "model=%%~fF"
    )
)
if not defined model goto usage
"%server%" --vocab-path "%~dp0rwkv_vocab_v20230424.txt" --state-db-path "%~dp0rwkv_sessions.db" --model-path "%model%"
:done
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%

:usage
echo Place one .pth or .rwkvq here or run start.cmd MODEL [options].
pause
exit /b 1

:cli
"%server%" %*
exit /b %errorlevel%
