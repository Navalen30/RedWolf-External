@echo off
setlocal enabledelayedexpansion

cls
echo.
echo ██████╗ ███████╗██████╗ ██╗    ██╗ ██████╗ ██╗     ███████╗
echo ██╔══██╗██╔════╝██╔══██╗██║    ██║██╔═══██╗██║     ██╔════╝
echo ██████╔╝█████╗  ██║  ██║██║ █╗ ██║██║   ██║██║     █████╗  
echo ██╔══██╗██╔══╝  ██║  ██║██║███╗██║██║   ██║██║     ██╔══╝  
echo ██║  ██║███████╗██████╔╝╚███╔███╔╝╚██████╔╝███████╗██║     
echo ╚═╝  ╚═╝╚══════╝╚═════╝  ╚══╝╚══╝  ╚═════╝ ╚══════╝╚═╝    
echo.
echo ============================================================
echo  AIMASSIST - DEPENDENCY INSTALLER ONLY
echo ============================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ✗ Python is not installed!
    echo.
    echo Please install Python from: https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation
    echo.
    pause
    exit /b 1
)

echo ✓ Python found
python --version
echo.

REM Install dependencies
echo Installing dependencies...
echo.

pip install numpy
pip install opencv-python
pip install mss
pip install onnxruntime
pip install pyautohotkey

echo.
echo ============================================================
echo ✓ All dependencies installed successfully!
echo ============================================================
echo.
pause
