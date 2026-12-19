# Classifying financial stability when labels are defined from the input variables: a feature-ablation experiment

Code, labelled data, results and figures for the article
"การจำแนกระดับความมั่นคงทางการเงินเมื่อป้ายกำกับนิยามจากตัวแปรนำเข้า: การทดลองตัดชุดตัวแปร".

All numbers in the article can be regenerated with the scripts and data in this repository.
Comments inside the scripts are in Thai. This README explains every file in English.

## Software

| Item | Version used |
| --- | --- |
| Orange (Python bundled with Orange) | 3.40.0 |
| scikit-learn | 1.5.2 |
| Python | 3.12 (Windows 10/11) |
| Node.js + Playwright (Chromium), web-app check only | Node.js 22 |

All scripts except `credit_score_independence.py`, `extra_metrics.py` and `check_web_app.js` run with the Python interpreter bundled with Orange 3.40.0.
On Windows this interpreter is usually `%LOCALAPPDATA%\Programs\Orange\python.exe`.
The scripts print a warning if the Orange or scikit-learn version differs.

## Data

`data/synthetic_personal_finance_dataset.csv` is the *Synthetic Personal Finance Dataset* by Arif Miah, Kaggle, Version 1 (23 July 2025).
It has 32,424 rows and 20 columns.
The data are synthetic and contain no information about real people.
The dataset is redistributed here under its original licence, Apache License 2.0.

## Folder layout

The Thai folder names are kept because the scripts refer to them.

| Folder | Meaning | Contents |
| --- | --- | --- |
| `data/` | raw data | Kaggle dataset (unchanged) |
| `ป้ายกำกับใหม่/` | labelled data | train/test split with the `financial_stability` label, label parameters, label log |
| `ผลรันใหม่/` | results | tuning, test-set metrics, statistical tests, supplementary experiments, figures |
| `ผลรันใหม่/predictions_v2/` | predictions | row-level test-set predictions and class probabilities of all five models in each scenario |
| `เว็บแอป/` | web app | demonstration web page (S3′ model), its build script and its browser check |

## Label definition (Equation 1)

`stability_score = 30·S′ + 25·V′ + 25·C′ + 20·(1 − P_D)`

- S′, V′ and C′ are `surplus_ratio`, `savings_to_income_ratio` and `credit_score`, min–max scaled with training-set values.
- P_D is the percentile rank of `debt_to_income_ratio` relative to the training set.
- Classes are formed from training-set tertiles: Unstable if the score is ≤ 43.54, Moderate if it is ≤ 56.44, and Stable otherwise.
- The data are split 80/20 with seed 2026 **before** the label is created (train 25,940 rows, test 6,484 rows).
- All parameters are stored in `ป้ายกำกับใหม่/label_parameters.json`.
- `stability_score` is kept in the CSV files for transparency. It must **never** be used as an input; the tuning script stops if it is.

## Scenarios

The variable sets are defined in `SCENARIOS` in `tune_orange.py`.

| Scenario | Inputs | Theoretical ceiling (Bayes accuracy) |
| --- | --- | --- |
| S1 | 19: 6 demographic + 9 loan/amount variables + credit_score + 3 ratios | 100% |
| S2 | 18: S1 without `surplus_ratio` | 100% |
| S3 | 16: demographics + financial amounts + credit_score | 100% |
| S3′ (`S3p`) | 10: financial amounts + credit_score | 100% |
| S4 | 15: S3 without credit_score | 68.18% (expected 67.91%) |
| S5 | 6: demographics only | 33.50% |

## How to reproduce (run from the repository root)

```
# 1. Labels and train/test split
python make_labels.py data/synthetic_personal_finance_dataset.csv ป้ายกำกับใหม่ --seed 2026

# 2. Hyper-parameter tuning, 5-fold CV on the training set only
python tune_orange.py ป้ายกำกับใหม่/finance_stability_train.csv ผลรันใหม่
python tune_orange.py ป้ายกำกับใหม่/finance_stability_train.csv ผลรันใหม่ --grid ext
python tune_orange.py ป้ายกำกับใหม่/finance_stability_train.csv ผลรันใหม่ --grid ext2 --scenarios S1,S2,S3,S4 --models NN

# 3. One-time test-set evaluation, then 10 repeated runs on 80% subsamples of the training set
python evaluate_orange.py ป้ายกำกับใหม่ ผลรันใหม่
python evaluate_orange.py ป้ายกำกับใหม่ ผลรันใหม่ --phase repeats

# 4. Supplementary analyses
python m2_controlled_experiment.py ป้ายกำกับใหม่ ผลรันใหม่    # controlled experiment (ρ)
python m3_lr_experiments.py ป้ายกำกับใหม่ ผลรันใหม่          # logistic regression mechanism
python permutation_importance.py ป้ายกำกับใหม่ ผลรันใหม่
python calibration_check.py ผลรันใหม่ --lang en              # reliability diagram
python credit_score_independence.py data/synthetic_personal_finance_dataset.csv   # needs only pandas + scikit-learn
python extra_metrics.py ผลรันใหม่                               # AUC, Precision, Recall, F1, MCC; needs only pandas + scikit-learn

# 5. Figures
python make_figure2.py ผลรันใหม่ --ci --lang en --out figure1_msu   # Figure 1 in the article
python make_figure3.py ผลรันใหม่ --lang en --out figure2_msu        # Figure 2 in the article
python make_figure_arch.py ผลรันใหม่                                # Figure 3 (web-app architecture)

# 6. Web app (needs ผลรันใหม่/models_v2/, which step 3 creates)
python เว็บแอป/build_web_app.py
node เว็บแอป/check_web_app.js เว็บแอป/web_app.html ป้ายกำกับใหม่/finance_stability_test.csv ผลรันใหม่/predictions_v2/S3p_test_predictions_v2.csv เว็บแอป/ผลตรวจ/web_app_v2_check
```

Notes:

- `tune_orange.py` resumes from where it stopped if it is run again.
- `--grid ext` and `--grid ext2` widen the search only where the best value lay on the edge of the search range. The rule for doing this was fixed before running.
- `make_labels_log.txt` also compares the labels with an earlier label file of the same formula. That file is not included, so this comparison is not reproduced; omit the optional third argument of `make_labels.py`.
- The fitted Orange models (`ผลรันใหม่/models_v2/*.pkcls`) are not included. They are pickle files and should not be opened from untrusted sources. Step 3 recreates them.
- The `*_run_log.txt` files record the software versions and dates of the original runs.
- The web-app folder and its four files were renamed after the original run (the suffix `_v2` was dropped). Log files such as `เว็บแอป/build_log.txt` and `เว็บแอป/ผลตรวจ/web_app_v2_check.txt` still show the original names. Output files of the analysis scripts keep their original `_v2` names because the scripts write them under those names.

## Result files (`ผลรันใหม่/`)

| File | Contents |
| --- | --- |
| `tuning_cv_results.csv` | CV accuracy of every configuration tried |
| `selected_configs.csv` | configuration chosen for each model × scenario (30 rows; used by step 3) |
| `test_metrics_v2.csv` | test CA with 95% Wilson CI, training CA, recall per class, QWK, Brier score, ceiling, % of ceiling, selected parameters |
| `mcnemar_v2.csv` | McNemar tests with Holm-adjusted p-values |
| `extra_metrics.csv` | macro AUC (one-vs-rest), macro Precision, macro Recall, macro F1 and MCC from the prediction files (accuracy re-checked against `test_metrics_v2.csv`) |
| `confusion_v2.csv` | confusion matrices |
| `ceilings_v2.json` | theoretical ceiling of each scenario |
| `repeat_runs_v2.csv` | mean ± SD of CA over 10 repeated runs |
| `controlled_experiment.csv`, `controlled_experiment_summary.csv` | controlled experiment on the share of unobserved variance (ρ) |
| `m3_results.csv` | logistic regression with log-transformed amounts (M3-ก) and with P_D (M3-ข) |
| `permutation_importance.csv` | permutation importance of the S3 Neural Network |
| `calibration_results.csv`, `calibration_bins.csv` | Brier score, ECE and reliability-diagram bins of the S3′ model |
| `figure1_msu.png`, `figure2_msu.png`, `figure_arch.png` | Figures 1–3 of the article |
| `figure_s_calibration.png` | reliability diagram |

## Web app (`เว็บแอป/`)

`web_app.html` is a single self-contained page that runs entirely in the browser and stores nothing the user enters.

The probability it shows is the probability that the model assigns a profile to a class **defined by Equation 1**.
It is not a measured probability of real financial stability.
Because S3′ has a 100% ceiling, the model in effect recovers the formula.

`ผลตรวจ/web_app_v2_check.txt` reports a browser-level check of all 6,484 test rows.
The page heading label was shortened after this check; nothing that the page computes was changed.

## Licence

- Code (scripts and web-app files): MIT License, see `LICENSE`.
- `data/synthetic_personal_finance_dataset.csv`: Apache License 2.0, see `data/NOTICE.txt`.
- The labelled files in `ป้ายกำกับใหม่/` and the prediction files are derived from that dataset; the Apache 2.0 notice in `data/NOTICE.txt` applies to them as well.

## Use of AI tools

Claude (Anthropic) helped write the Python scripts, build the HTML page and edit the language of the article.
The researchers ran the analysis scripts on their own machines.
The exception is the automated browser check of the web page, which was run in Claude's environment.
