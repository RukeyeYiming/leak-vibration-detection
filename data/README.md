# Dataset Instructions

This folder documents **how to obtain and organize the dataset** used by this project. The raw data is **not** uploaded to GitHub because it is a large public dataset distributed under its own license; it is downloaded from the official source below.

## 1. Dataset Identity

- **Name:** LeakTestbed — leak simulations on an experimental water-distribution testbed (accelerometer recordings).
- **Version used:** Mendeley Data **Version 2**.
- **Official URL:** <https://data.mendeley.com/datasets/xw44wv2g88/2>
- **DOI:** `10.17632/xw44wv2g88.2`
- **Dataset license:** **CC BY 4.0** (reuse allowed with attribution).
- **Testbed descriptor paper:** Aghashahi, M., Sela, L., and Banks, M. K., “Benchmarking dataset for leak detection and localization in water distribution systems,” *Data in Brief*, vol. 48, art. 109148, 2023, DOI `10.1016/j.dib.2023.109148`.

If the direct link changes, search Mendeley Data for **LeakTestbed**, or resolve the DOI `10.17632/xw44wv2g88.2`.

## 2. Download Steps

1. Open the official dataset URL in a browser.
2. Use the **Download** control on the Mendeley page to obtain the compressed archive (the accelerometer recordings are the relevant part).
3. Unzip the archive. You should obtain an **`Accelerometer/`** folder containing many CSV files organized in sub-folders.

No login token, API key, or private credential is required. Do **not** commit any account credential to the repository.

## 3. Expected Directory Layout

Place the extracted `Accelerometer/` folder in the **repository root**, at the same level as `01_build_index.py`:

```text
leak-vibration-detection/
├── Accelerometer/            # <- downloaded dataset goes here (ignored by Git)
│   └── ...sub-folders with *.csv (scanned recursively; names need not be changed)
├── 01_build_index.py
├── 01_preprocess.py
├── 03_all_models.py
└── ...
```

The scripts scan `Accelerometer/` **recursively**, so the exact sub-folder names from the archive do not have to be renamed. File names encode the experimental condition through tokens such as:

- topology: `BR` (branched), `LO` (looped);
- leak condition: `CC`, `GL`, `LC`, `NL` (no leak), `OL`;
- flow condition: `ND`, `0.18 LPS`, `0.47 LPS`, `Transient`;
- sensor channel: `A1`, `A2`.

Only channels **A1 and A2** are used. Across the selected subset, the 80 CSV files correspond to **40 independent runs** (one A1 file plus one A2 file per run).

## 4. File Format and Measured Properties

- Each CSV has two columns: `Sample`, `Value`.
- Measured sampling rate: approximately **25,601.64 Hz** (the nominal 51,200 Hz label in the documentation is not the effective rate of these files).
- Recording duration: approximately **33.97–40.96 s** per file; row counts range roughly from 869,713 to 1,048,572; `Value` lies roughly in −0.031 to +0.029.
- These properties are probed directly by `02_probe_detail.py` and `03_deep_diagnose.py`; preprocessing relies on the **measured**, not nominal, rate.

## 5. Preprocessing Steps

From the repository root:

```bash
python 01_build_index.py     # writes index_accelerometer.csv (relative paths + parsed labels)
python 01_preprocess.py      # writes dataset_windows.npz
```

`01_preprocess.py` performs:

1. anti-alias low-pass filtering and decimation (`scipy.signal.decimate`, zero-phase) from about 25,600 Hz to **2,560 Hz** (factor 10);
2. uniform use of the first **33 seconds**;
3. cutting into non-overlapping **1-second windows of 2,560 points**;
4. run-level split **before windowing**, seed **118**, 20/10/10 runs (A1 and A2 always in the same split);
5. Z-score normalization using mean and standard deviation fitted on the training set only.

The generated **`dataset_windows.npz`** (also ignored by Git) contains:

| Key | Meaning |
|---|---|
| `X_train`, `X_val`, `X_test` | Normalized windows, shape (n_windows, 2560) |
| `y_train`, `y_val`, `y_test` | Binary labels (0 = normal, 1 = leak) |
| `train_runs`, `val_runs`, `test_runs` | Run names in each split |
| `name_train`, `name_val`, `name_test` | Run name attached to every window (for per-run analysis) |
| `mu`, `sd` | Training-set mean and standard deviation used for normalization |

Window counts are **1320 / 660 / 660** for train / validation / test; the test set has 132 normal and 528 leak windows (660 total).

## 6. Reproducing Without Re-downloading

If `dataset_windows.npz` and the five files in `models/` are already present, the evaluation and analysis scripts can run without re-extracting the raw CSV. Re-download the raw archive only if you need to rerun `01_build_index.py`, `01_preprocess.py`, `02_probe_detail.py`, `03_deep_diagnose.py`, or `07_demo_leak_onset.py` (the last reads one raw normal and one raw leak recording for the spliced demo).

## 7. Attribution and Redistribution

The dataset remains the property of its authors and is used under **CC BY 4.0**. Per the license and the assignment rules, the raw dataset is **not** re-uploaded to this repository; users download it from the official source and attribute the authors. Cite both the dataset and the descriptor paper in any derived work.

## 8. Troubleshooting

- **Nested unzip:** if extraction creates an extra outer folder, move the inner `Accelerometer/` folder to the repository root.
- **Path with spaces or non-ASCII characters:** the scripts use the script file’s own directory and recursive globbing; keep the folder name unchanged where possible, but spaces in `0.18 LPS` are handled by the file-name parser.
- **CSV encoding:** index/result tables are written with `utf-8-sig` so Chinese-language Windows Excel opens them without garbled text.
- **Missing NPZ:** rerun `python 01_preprocess.py` after confirming `Accelerometer/` and `index_accelerometer.csv` exist.
