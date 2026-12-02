@echo off
REM ============================================================
REM Step 1: build the CSV index and preprocess dataset_windows.npz
REM Run this AFTER placing the downloaded Accelerometer/ folder
REM in the repository root (see data/README.md).
REM ============================================================
cd /d "%~dp0.."
echo === [1/2] Building file index (01_build_index.py) ===
python 01_build_index.py
echo.
echo === [2/2] Preprocessing: decimate to 2560 Hz, 1-s windows, split ===
python 01_preprocess.py
echo.
echo Finished. If there is no error above, run 2_train.bat next.
pause
