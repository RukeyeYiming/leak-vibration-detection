# Model Checkpoints

This folder contains the five trained checkpoints used by `verify_results.py`, `07_demo_leak_onset.py`, and the hybrid/demo scripts. Total size is about **2.04 MB**, so they are committed directly to GitHub (no external download is needed).

| File | Method | Saved by |
|---|---|---|
| `iforest.joblib` | Isolation Forest | `03_all_models.py` |
| `svm.joblib` | RBF-kernel SVM | `03_all_models.py` |
| `rf.joblib` | Random Forest (100 trees, class-balanced, seed 42) | `03_all_models.py` |
| `cnn.pt` | 1D-CNN weights (seed 42) | `03_all_models.py` |
| `tcn.pt` | 1D-TCN weights (seed 42) | `03_all_models.py` |

## Regenerating the checkpoints

```bash
python 03_all_models.py
```

Running the training script recreates (and overwrites) these five files. The classical models and the seed-42 deep-learning weights are deterministic for the fixed split; the reported CNN/TCN table metrics average three seeds (42, 123, 2024), whereas the saved `.pt` files store the first seed (42), which is why `verify_results.py` reports the deep metrics as “close to the three-seed mean” rather than exactly equal.

> If this folder is empty in a freshly downloaded zip, run `03_all_models.py` once after preprocessing, or copy the five checkpoint files from the original experiment folder into this directory.
