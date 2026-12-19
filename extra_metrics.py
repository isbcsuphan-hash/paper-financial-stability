"""Supplementary test-set metrics: macro AUC (one-vs-rest), macro Precision, macro Recall, macro F1 and MCC
for every model and scenario, computed from the row-level prediction files written by evaluate_orange.py.
A check compares the recomputed accuracy with test_ca in test_metrics_v2.csv.

Run (from the code folder):
    python extra_metrics.py "../ผลรันใหม่"
Output: extra_metrics.csv in the same results folder.
"""
import os
import sys

import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)

res = sys.argv[1]
SC = ["S1", "S2", "S3", "S3p", "S4", "S5"]
MODELS = ["Tree", "Random Forest", "Logistic Regression", "kNN", "Neural Network"]
CLASSES = ["Moderate", "Stable", "Unstable"]

tm = pd.read_csv(os.path.join(res, "test_metrics_v2.csv"), encoding="utf-8-sig")
rows, worst = [], 0.0
for s in SC:
    p = pd.read_csv(os.path.join(res, "predictions_v2", f"{s}_test_predictions_v2.csv"), encoding="utf-8-sig")
    y = p["financial_stability"]
    for m in MODELS:
        yhat = p[m]
        prob = p[[f"{m} P({c})" for c in CLASSES]].to_numpy()
        prob = prob / prob.sum(axis=1, keepdims=True)
        acc = accuracy_score(y, yhat)
        ref = float(tm.loc[(tm.scenario == s) & (tm.model == m), "test_ca"].iloc[0])
        worst = max(worst, abs(acc - ref))
        rows.append(dict(
            scenario=s, model=m, n=len(y), accuracy=round(acc, 5),
            auc_macro_ovr=round(roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=CLASSES), 4),
            precision_macro=round(precision_score(y, yhat, average="macro", labels=CLASSES, zero_division=0), 4),
            recall_macro=round(recall_score(y, yhat, average="macro", labels=CLASSES, zero_division=0), 4),
            f1_macro=round(f1_score(y, yhat, average="macro", labels=CLASSES, zero_division=0), 4),
            mcc=round(matthews_corrcoef(y, yhat), 4)))

out = os.path.join(res, "extra_metrics.csv")
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).to_string(index=False))
print(f"\nCheck: largest difference from test_ca in test_metrics_v2.csv = {worst:.6f}")
print("PASS" if worst < 1e-4 else "FAIL: accuracy does not match test_metrics_v2.csv")
print(f"Saved {out}")
