@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "ROOT_DIR=%CD%"
set "API_HOST=127.0.0.1"
if "%STONEFISH_API_PORT%"=="" set "STONEFISH_API_PORT=8765"
set "API_PORT=%STONEFISH_API_PORT%"
set "API_RELOAD=--reload"
set "OPEN_BROWSER=1"
set "DRY_RUN=0"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--reload" set "API_RELOAD=--reload"
if /i "%~1"=="--no-reload" set "API_RELOAD="
if /i "%~1"=="--no-open" set "OPEN_BROWSER=0"
if /i "%~1"=="--check" set "DRY_RUN=1"
shift
goto parse_args
:args_done

:: 1. Resolve Python (.venv preferred)
set "PY_EXE="
if exist "%ROOT_DIR%\.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT_DIR%\.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if !errorlevel!==0 set "PY_EXE=python"
)
if "%PY_EXE%"=="" (
    echo [ERROR] Could not find .venv or system Python.
    pause
    exit /b 1
)

:: 2. Check Node.js / npm
where npm >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Node.js / npm is not installed or not in PATH.
    echo         Install Node.js 20+ from https://nodejs.org/ and retry.
    pause
    exit /b 1
)

if "%DRY_RUN%"=="1" (
    echo [CHECK OK] ROOT=%ROOT_DIR% PY=%PY_EXE% API=http://%API_HOST%:%API_PORT% RELOAD=%API_RELOAD% OPEN=%OPEN_BROWSER%
    exit /b 0
)

if not exist "%ROOT_DIR%\frontend\node_modules" (
    echo [Stonefish] Installing frontend dependencies...
    pushd "%ROOT_DIR%\frontend"
    call npm install
    if errorlevel 1 (
        popd
        pause
        exit /b 1
    )
    popd
)

:: 3. Start Local REST API Server in a dedicated console window (skip if already running)
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://%API_HOST%:%API_PORT%/api/health; exit 0 } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
    echo [Stonefish] Starting API server at http://%API_HOST%:%API_PORT% %API_RELOAD% ...
    start "Stonefish API Server (%API_HOST%:%API_PORT%)" cmd /k "cd /d "%ROOT_DIR%" && "%PY_EXE%" -m src.main api --host %API_HOST% --port %API_PORT% %API_RELOAD%"
) else (
    echo [Stonefish] API server is already running at http://%API_HOST%:%API_PORT%.
)

:: 4. Open default web browser once Vite comes up (background helper)
if "%OPEN_BROWSER%"=="1" (
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://localhost:5173; Start-Process 'http://localhost:5173'; break } catch { Start-Sleep -Milliseconds 500 } }"
)

:: 5. Start Vite Web Frontend Dev Server in current window
title Stonefish Web Frontend (http://localhost:5173)
echo [Stonefish] Starting Vite Web Frontend at http://localhost:5173 ...
echo             Press Ctrl+C here to stop Vite, and close the API Server window when done.
cd /d "%ROOT_DIR%\frontend"
call npm run dev
if errorlevel 1 pause
exit /b %errorlevel%
