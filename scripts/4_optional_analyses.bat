@echo off
REM ============================================================
REM Optional analyses: label budget, hybrids, condition analysis,
REM SHAP interpretability, and the spliced-signal reaction-time demo.
REM ============================================================
cd /d "%~dp0.."
echo === Label-budget experiment (08_label_budget.py) ===
python 08_label_budget.py
echo === Hybrid models IF+SVM / IF+CNN (09_hybrid_models.py) ===
python 09_hybrid_models.py
echo === Condition analysis, Recall@FPR, bootstrap CI (11_condition_analysis.py) ===
python 11_condition_analysis.py
echo === SHAP / feature importance (10_shap_explain.py; needs: pip install shap) ===
python 10_shap_explain.py
echo === Spliced-signal reaction-time demo (07_demo_leak_onset.py) ===
python 07_demo_leak_onset.py
pause
