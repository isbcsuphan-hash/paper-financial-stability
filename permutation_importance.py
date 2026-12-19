"""Permutation importance (financial stability label study)

ข้อกำหนดที่ตกลงไว้ก่อนรัน (14 ธ.ค. 2569)
  1. แบบจำลอง: Neural Network ของ S3 (CV สูงสุดในขั้นที่ 1) ค่าที่ล็อกไว้ ฝึกใหม่บนชุดฝึกเต็ม
     test CA ต้องตรง test_metrics_v2.csv ไม่ตรงให้หยุด
  2. สลับค่าทีละตัวแปรในชุดทดสอบ ตัวแปรละ 10 รอบ (ค่าสุ่มคงที่ 2026) รายงานค่า CA ที่ลดลง เฉลี่ย ± SD ครบ 16 ตัวแปร
  3. ตัวเทียบ: Information Gain Ratio จากชุดฝึก และสหสัมพันธ์อันดับ Spearman ระหว่างสองวิธี
  4. คาดไว้ก่อนรัน: ตัวแปรในสูตรป้ายกำกับ (credit_score, รายได้, รายจ่าย, เงินออม, EMI) สำคัญสูง
     ตัวแปรประชากรศาสตร์ 6 ตัวใกล้ 0 ถ้าไม่เป็นแบบนี้ต้องรายงานตามจริง
  5. ตัวแปรที่สัมพันธ์กันจะแบ่งความสำคัญกัน ค่าบอกว่าแบบจำลองใช้ตัวแปรใด ไม่ได้บอกว่าเป็นสาเหตุ

วิธีรัน (วางไว้โฟลเดอร์ แก้ไขรอบ1):
  & $py permutation_importance.py "ป้ายกำกับใหม่" "ผลรันใหม่"

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่: permutation_importance.csv, permutation_run_log.txt (ไม่แก้ไฟล์ผลเดิม)
"""
import argparse
import csv
import importlib.util
import os
import platform
from datetime import datetime

import numpy as np
import Orange
import sklearn
from Orange.data import Table
from Orange.preprocess.score import GainRatio
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("tune_orange")
E = _load("evaluate_orange")
SCEN, MODEL, N_REPEATS, SEED = "S3", "Neural Network", 10, 2026
IN_FORMULA = {"credit_score", "monthly_income_usd", "monthly_expenses_usd", "savings_usd", "monthly_emi_usd"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir")
    ap.add_argument("out_dir")
    args = ap.parse_args()
    if Orange.version.version != "3.40.0" or sklearn.__version__ != "1.5.2":
        print(f"คำเตือน: Orange {Orange.version.version} / scikit-learn {sklearn.__version__} "
              "ไม่ตรงกับที่ใช้ในขั้นที่ 1–2 (3.40.0 / 1.5.2)", flush=True)
    log = [f"[{datetime.now():%Y-%m-%d %H:%M:%S}] permutation importance Orange {Orange.version.version}, "
           f"scikit-learn {sklearn.__version__}, Python {platform.python_version()}, {platform.platform()}"]
    sel = E.load_selected(os.path.join(args.out_dir, "selected_configs.csv"))
    best = max(["Tree", "Random Forest", "Logistic Regression", "kNN", MODEL], key=lambda m: sel[(SCEN, m)]["cv_ca"])
    assert best == MODEL, f"แบบจำลอง CV สูงสุดใน S3 คือ {best} ไม่ใช่ {MODEL} ตามที่ตกลง หยุดรัน"
    ref = None
    with open(os.path.join(args.out_dir, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["scenario"] == SCEN and r["model"] == MODEL:
                ref = float(r["test_ca"])

    train_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_train.csv"))
    test_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_test.csv"))
    dom = E.subset(train_full, SCEN)
    tr, te = train_full.transform(dom), test_full.transform(dom)
    model = T.make_learner(MODEL, sel[(SCEN, MODEL)]["cfg"])(tr)
    y = np.asarray(te.Y)
    base = float(np.mean(model(te) == y))
    if abs(base - ref) > 1e-4:
        raise SystemExit(f"test CA {base:.5f} ไม่ตรง test_metrics_v2.csv {ref:.5f} หยุดรัน")
    log.append(f"ตรวจ: NN S3 ฝึกใหม่ได้ test CA {base:.5f} ตรง test_metrics_v2.csv")

    gr = GainRatio()(tr)  # คะแนนต่อตัวแปร คำนวณจากชุดฝึก
    rs = np.random.RandomState(SEED)
    rows = []
    for j, var in enumerate(dom.attributes):
        drops = []
        for _ in range(N_REPEATS):
            X = te.X.copy()
            X[:, j] = X[rs.permutation(len(X)), j]
            drops.append(base - float(np.mean(model(Table.from_numpy(dom, X, te.Y)) == y)))
        rows.append(dict(feature=var.name, in_label_formula=var.name in IN_FORMULA,
                         perm_drop_mean=round(float(np.mean(drops)), 5),
                         perm_drop_sd=round(float(np.std(drops, ddof=1)), 5),
                         gain_ratio_train=round(float(gr[j]), 5)))
        print(f"{var.name:28} ลดลง {100 * np.mean(drops):6.2f} ± {100 * np.std(drops, ddof=1):.2f} จุด  "
              f"Gain Ratio {gr[j]:.4f}", flush=True)
    rows.sort(key=lambda r: -r["perm_drop_mean"])
    for i, r in enumerate(rows, 1):
        r["rank_perm"] = i
    for i, r in enumerate(sorted(rows, key=lambda r: -r["gain_ratio_train"]), 1):
        r["rank_gain_ratio"] = i
    rho, p = spearmanr([r["perm_drop_mean"] for r in rows], [r["gain_ratio_train"] for r in rows])
    demo = [r for r in rows if r["feature"] in T.DEMO]
    log.append(f"Spearman ระหว่าง permutation กับ Gain Ratio = {rho:.3f} (p = {p:.3g}, n = {len(rows)})")
    log.append("ตัวแปรประชากรศาสตร์ ค่าลดลงสูงสุด {:.2f} จุด".format(100 * max(r["perm_drop_mean"] for r in demo)))
    log.append("5 อันดับแรก (permutation): " + ", ".join(r["feature"] for r in rows[:5]))
    with open(os.path.join(args.out_dir, "permutation_importance.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out_dir, "permutation_run_log.txt"), "a", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
