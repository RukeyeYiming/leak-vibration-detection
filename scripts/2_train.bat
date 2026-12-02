@echo off
REM ============================================================
REM Step 2: train and evaluate all six methods.
REM Outputs: results_6models.csv (repo root) and five files in models/
REM ============================================================
cd /d "%~dp0.."
echo === Training and evaluating the six methods (03_all_models.py) ===
python 03_all_models.py
echo.
echo Finished. Run 3_evaluate.bat next to reload checkpoints and verify metrics.
pause
