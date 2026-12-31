@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
cd /d "%~dp0"

set "ROOT_DIR=%CD%"
set "NO_PAUSE=0"
set "PY_ARGS="

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--no-pause" (
    set "NO_PAUSE=1"
) else if /i "%~1"=="-h" (
    set "NO_PAUSE=1"
    set "PY_ARGS=!PY_ARGS! --help"
) else if /i "%~1"=="--help" (
    set "NO_PAUSE=1"
    set "PY_ARGS=!PY_ARGS! --help"
) else (
    set "PY_ARGS=!PY_ARGS! %1"
)
shift
goto parse_args
:args_done

:: Resolve Python executable (.venv preferred)
set "PY_EXE="
if exist "%ROOT_DIR%\.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if !errorlevel!==0 set "PY_EXE=python"
)
if "%PY_EXE%"=="" (
    echo [ERROR] Could not find .venv or system Python.
    echo         Create .venv or install Python 3.12+ and retry.
    if "%NO_PAUSE%"=="0" pause
    exit /b 1
)

title Stonefish - Update Game Data
echo ========================================================================
echo [Stonefish] Game Data Cache Updater
echo   Python : %PY_EXE%
echo   Root   : %ROOT_DIR%
if not "%PY_ARGS%"=="" echo   Args   :%PY_ARGS%
echo ========================================================================
echo.

"%PY_EXE%" -m src.core.update_data %PY_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo ========================================================================
if "%EXIT_CODE%"=="0" (
    echo [DONE] Update pipeline completed successfully.
) else (
    echo [FAILED] Update pipeline exited with code %EXIT_CODE%.
)
echo ========================================================================

if "%NO_PAUSE%"=="0" pause
exit /b %EXIT_CODE%
