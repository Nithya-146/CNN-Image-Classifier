@echo off
echo ============================================================
echo   CIFAR-10 Image Classifier — Setup ^& Launcher
echo ============================================================

:: Create virtual environment if needed
if not exist "venv\" (
    echo [1/4] Creating virtual environment...
    python -m venv venv
)

:: Activate venv
echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

:: Install dependencies
echo [3/4] Installing dependencies...
pip install -r requirements.txt --quiet

:: Create output dirs
if not exist "models\" mkdir models
if not exist "plots\"  mkdir plots

echo.
echo ============================================================
echo  What would you like to do?
echo  1. Train CNN from scratch     (train_cnn.py)
echo  2. Train MobileNetV2          (train_mobilenet.py)
echo  3. Compare models             (compare_models.py)
echo  4. Launch Streamlit app       (app.py)
echo  5. Run full pipeline (1+2+3+4)
echo ============================================================
set /p choice="Enter choice [1-5]: "

if "%choice%"=="1" (
    echo Running CNN training...
    python train_cnn.py
)
if "%choice%"=="2" (
    echo Running MobileNetV2 training...
    python train_mobilenet.py
)
if "%choice%"=="3" (
    echo Comparing models...
    python compare_models.py
)
if "%choice%"=="4" (
    echo [4/4] Launching Streamlit app...
    streamlit run app.py
)
if "%choice%"=="5" (
    echo Running full pipeline...
    python train_cnn.py
    python train_mobilenet.py
    python compare_models.py
    streamlit run app.py
)

pause
