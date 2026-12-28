@echo off
setlocal DisableDelayedExpansion
if "%~1"=="--help" goto cli
if "%~1"=="--version" goto cli
if "%~1"=="-v" goto cli
set "model=%~f1"
pushd "%~dp0" || exit /b 1
if defined model goto launch
for %%F in (*.pth *.rwkvq) do (
    if defined model goto usage
    set "model=%%~fF"
)
:launch
if not defined model goto usage
if not exist "%model%" goto usage
rwkv_lighting_cuda.exe --model-path "%model%" --vocab-path rwkv_vocab_v20230424.txt
set "result=%errorlevel%"
popd
if not "%result%"=="0" pause
exit /b %result%
:usage
echo Place one .pth or .rwkvq here or drag a model onto start.cmd.
popd
pause
exit /b 1
:cli
"%~dp0rwkv_lighting_cuda.exe" %*
exit /b %errorlevel%
