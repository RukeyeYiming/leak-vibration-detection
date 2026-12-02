@echo off
REM ============================================================
REM Step 3: reload saved checkpoints and cross-check the CSV metrics.
REM Requires dataset_windows.npz (from step 1) and models/ (from step 2,
REM or the checkpoints shipped with the repository).
REM ============================================================
cd /d "%~dp0.."
echo === Reloading checkpoints and verifying reported metrics (verify_results.py) ===
python verify_results.py
pause
