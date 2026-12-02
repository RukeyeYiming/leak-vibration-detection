# Figures

This folder stores the **frozen result figures** used by the final paper and presentation. The plotting scripts write a PNG of the same name into the **repository root** when they run; the canonical, paper-ready copies are kept here.

| File | Generating script | Content | Used in |
|---|---|---|---|
| `demo_leak_onset.png` | `07_demo_leak_onset.py` | Alarm timeline of CNN/TCN on a **manually spliced** normal→leak signal; first alarm at 6.00 s (1.00 s after transition) | Reaction-time / demo analysis; must keep the “spliced demo, not real onset detection” caption |
| `label_budget.png` | `08_label_budget.py` | F1 (mean ± std over 3 label seeds) of SVM/RF/CNN/TCN at 10%/25%/50%/100% label budgets | Label-budget analysis |
| `rf_importance.png` | `10_shap_explain.py` | Random-Forest built-in feature importance over the 20 features | Interpretability |
| `shap_global.png` | `10_shap_explain.py` | Global mean absolute SHAP value per feature | Interpretability |
| `shap_single.png` | `10_shap_explain.py` | SHAP contribution for one correctly classified leak window | Single-sample case explanation |

## Regenerating the figures

```bash
python 07_demo_leak_onset.py
python 08_label_budget.py
python 10_shap_explain.py     # requires the optional `shap` package
```

After running, copy the resulting PNG files from the repository root into this `figures/` folder before committing, so the repository contains the figures even before a reviewer reruns the code.

## Note on `11_condition_analysis.py`

`11_condition_analysis.py` reports condition-group detection rates, Recall@FPR (1%/5%/10%), and run-level bootstrap 95% confidence intervals; it saves these to `results/condition_detection_rate.csv`, `results/recall_at_fpr.csv`, and `results/bootstrap_ci.csv` (no figure is produced). The corresponding tables in the paper are taken from these CSV files and from `results/results_6models.csv`.
