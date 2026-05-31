@echo off
cd /d "%~dp0"

REM Activate existing virtual environment if present.
if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else (
    echo Virtual environment not found. Creating .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Ensure Python is installed and on PATH.
        pause
        exit /b 1
    )
    call ".venv\Scripts\activate.bat"
    python -m pip install --upgrade pip
    if exist "requirements.txt" (
        pip install -r requirements.txt
    )
)

echo Starting Eye Disease Detection app...
python app.py
pause
