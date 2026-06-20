@echo off
title LIVE PUZZLE Launcher
echo ====================================
echo        Starting LIVE PUZZLE...
echo ====================================
cd /d "%~dp0"

:: Check for virtual environment and activate it if present
if exist venv\Scripts\activate.bat (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
) else if exist .venv\Scripts\activate.bat (
    echo Activating virtual environment...
    call .venv\Scripts\activate.bat
) else (
    echo [Info] Running with system Python...
)

:: Run the game
python main.py

:: If the game crashed, keep the window open to show the error
if %errorlevel% neq 0 (
    echo.
    echo [Error] The game closed unexpectedly (Exit Code: %errorlevel%).
    pause
)
