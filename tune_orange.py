"""ขั้นที่ 1 ของแผนการทดลอง: ปรับค่าพารามิเตอร์ด้วย CV บนชุดฝึก (financial stability label study)

สคริปต์นี้เรียก learner ตัวเดียวกับที่วิดเจ็ตของ Orange 3.40 สร้าง ด้วยค่าตั้งเดียวกับวิดเจ็ต
(ตรวจจากซอร์สโค้ดของวิดเจ็ตและไฟล์ orange_S3.ows ของทีม) ผลจึงเหมือนต่อหลาย learner
เข้า Test and Score แล้วเลือก Cross validation ใน GUI

  - Preprocess (one-hot + standardize) ต่อเข้า Logistic Regression, kNN, Neural Network
  - Tree, Random Forest, kNN, Neural Network เป็น Fitter: วิดเจ็ตใช้ preprocessor ค่าเริ่มต้นของ Orange ด้วย
  - Test and Score ใช้ random_state = 42 ในการแบ่ง fold
  - Replicable training: Random Forest random_state = 0, Neural Network random_state = 1

วิธีรัน (ใช้ Python ที่ติดตั้ง Orange 3.40.0 อยู่):
  python tune_orange.py <finance_stability_train.csv> <โฟลเดอร์ผลลัพธ์>
  ตัวเลือก: --scenarios S1,S3   --models Tree,LR   --folds 5   --limit 3000 (ทดลองกับข้อมูลบางส่วน)

รันต่อจากที่ค้างได้: ถ้าหยุดกลางทาง ให้รันคำสั่งเดิมซ้ำ สคริปต์จะข้ามชุดค่าที่มีผลแล้วใน tuning_cv_results.csv

ผลลัพธ์
  tuning_cv_results.csv   ผล CV ของทุกชุดค่า (CA รวมทุก fold, SD ระหว่าง fold, เวลา)
  selected_configs.csv    ชุดค่าที่เลือกของแต่ละแบบจำลองในแต่ละสถานการณ์ (ใช้ตั้งวิดเจ็ตในขั้นที่ 2)
  tuning_run_log.txt      เวอร์ชันซอฟต์แวร์และเวลาที่รัน
"""
import argparse
import csv
import itertools
import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import Orange
import sklearn
from Orange.classification.logistic_regression import LogisticRegressionLearner
from Orange.data import Domain, Table
from Orange.evaluation import CA, CrossValidation
from Orange.modelling import Fitter, KNNLearner, NNLearner, RandomForestLearner
from Orange.modelling.tree import TreeLearner
from Orange.preprocess import Continuize, Normalize

# ---------------- สถานการณ์ ----------------
DEMO = ["age", "gender", "education_level", "employment_status", "job_title", "region"]
FIN = ["monthly_income_usd", "monthly_expenses_usd", "savings_usd", "has_loan", "loan_type",
       "loan_amount_usd", "loan_term_months", "monthly_emi_usd", "loan_interest_rate_pct"]
RATIOS = ["surplus_ratio", "savings_to_income_ratio", "debt_to_income_ratio"]
SCENARIOS = {
    "S1": DEMO + FIN + ["credit_score"] + RATIOS,
    "S2": DEMO + FIN + ["credit_score"] + RATIOS[1:],
    "S3": DEMO + FIN + ["credit_score"],
    "S3p": FIN + ["credit_score"],          # S3′
    "S4": DEMO + FIN,
    "S5": DEMO,
}
EXPECTED_N = {"S1": 19, "S2": 18, "S3": 16, "S3p": 10, "S4": 15, "S5": 6}
TARGET = "financial_stability"

# ---------------- ช่วงค้นหา (ค่าแรกของแต่ละรายการคือค่าเริ่มต้นหรือค่าที่ง่ายกว่า) ----------------
GRIDS = {
    "Tree": [dict(max_depth=d, min_leaf=l, majority=m)
             for d, l, m in itertools.product([10, 100], [20, 2], [95, 100])],
    "Random Forest": [dict(n_trees=n, max_features=f, min_split=s)
                      for n, f, s in itertools.product([100, 300], [None, 10], [5, 20])],
    "Logistic Regression": [dict(penalty=p, C=c)
                            for p, c in itertools.product(["l2", "l1"], [1, 0.1, 0.01, 10])],
    "kNN": [dict(k=k, metric=m) for k, m in itertools.product([15, 31, 51, 101], ["euclidean", "manhattan"])],
    "Neural Network": [dict(hidden=h, alpha=a)
                       for h, a in itertools.product([(64,), (128,), (64, 64), (128, 64)], [0.0001, 0.001])],
}
SHORT = {"Tree": "Tree", "RF": "Random Forest", "LR": "Logistic Regression", "kNN": "kNN", "NN": "Neural Network"}

# ---------------- ขั้นที่ 1b: ขยายช่วงค้นหา (--grid ext) ----------------
# ใช้ตามกฎที่กำหนดไว้ก่อนรัน: ค่าที่ดีที่สุดอยู่ที่ขอบช่วงและ CA ยังเพิ่มขึ้นเข้าหาขอบ
#   Random Forest: max_features 10 (ขอบบน) ดีกว่าค่าเริ่มต้น 2–5 จุด → ลอง 15, 20, ทุกคอลัมน์ (ตัดไม่ให้เกินจำนวนคอลัมน์)
#   Tree: min_leaf 2 (ขอบล่าง) ที่ความลึก 100 → ลอง min_leaf 1
#   kNN: S3′ เลือก k = 15 (ขอบล่าง) → ลอง k = 5, 9 ทุกสถานการณ์
#   Neural Network: S4 เลือกเครือข่ายเล็กสุด (64) และ CA ต่างกันถึง 5 จุด → ลองชั้นซ่อน 16, 32
#   Logistic Regression: ค่าที่เลือกอยู่ภายในช่วง ไม่ขยาย
EXT_GRIDS = {
    "Tree": [dict(max_depth=100, min_leaf=1, majority=m) for m in [95, 100]],
    "Random Forest": [dict(n_trees=300, max_features=f, min_split=s)
                      for f, s in itertools.product([15, 20, "all"], [5, 20])],
    "Logistic Regression": [],
    "kNN": [dict(k=k, metric=m) for k, m in itertools.product([5, 9], ["euclidean", "manhattan"])],
    "Neural Network": [dict(hidden=h, alpha=a) for h, a in itertools.product([(16,), (32,)], [0.0001, 0.001])],
}

# ---------------- ขั้นที่ 1c: ขยายรอบสุดท้าย (--grid ext2) ----------------
# กฎเดิม: NN S1–S4 เลือกชั้นซ่อน 16 (ขอบล่างหลังขั้นที่ 1b) และ CA เพิ่มขึ้นเข้าหาขอบ (16 > 32 > 64)
# ประกาศล่วงหน้า: เป็นการขยายรอบสุดท้าย ถ้าค่าที่ดีที่สุดยังอยู่ที่ขอบ (4) จะไม่ขยายต่อ และรายงานเป็นข้อจำกัด
# รหัสชุดค่าต่อจากช่วงหลักและขั้นที่ 1b (NN: 13–16)
EXT2_GRIDS = {
    "Tree": [],
    "Random Forest": [],
    "Logistic Regression": [],
    "kNN": [],
    "Neural Network": [dict(hidden=h, alpha=a) for h, a in itertools.product([(4,), (8,)], [0.0001, 0.001])],
}


def preprocess_widget():
    """วิดเจ็ต Preprocess ของทีม: Continuize (One feature per value) + Normalize (Standardize μ=0, σ²=1)"""
    return [Continuize(multinomial_treatment=Continuize.Indicators),
            Normalize(norm_type=Normalize.NormalizeBySD)]


def make_learner(model, cfg):
    if model == "Tree":  # owtree.learner_kwargs
        learner = TreeLearner(max_depth=cfg["max_depth"], min_samples_split=5, min_samples_leaf=cfg["min_leaf"],
                              binarize=True, sufficient_majority=cfg["majority"] / 100, preprocessors=None)
    elif model == "Random Forest":  # owrandomforest.create_learner
        kw = dict(n_estimators=cfg["n_trees"], random_state=0, min_samples_split=cfg["min_split"])
        if cfg["max_features"] is not None:
            kw["max_features"] = cfg["max_features"]
        learner = RandomForestLearner(preprocessors=None, **kw)
    elif model == "Logistic Regression":  # owlogisticregression.create_learner
        learner = LogisticRegressionLearner(penalty=cfg["penalty"], dual=False, tol=0.0001, C=cfg["C"],
                                            class_weight=None, fit_intercept=True, intercept_scaling=1.0,
                                            max_iter=10000, preprocessors=preprocess_widget(), random_state=0)
    elif model == "kNN":  # owknn.create_learner
        learner = KNNLearner(n_neighbors=cfg["k"], metric=cfg["metric"], weights="uniform",
                             preprocessors=preprocess_widget())
    elif model == "Neural Network":  # owneuralnetwork.create_learner
        learner = NNLearner(hidden_layer_sizes=cfg["hidden"], activation="relu", solver="adam", alpha=cfg["alpha"],
                            random_state=1, max_iter=1000, preprocessors=preprocess_widget())
    else:
        raise ValueError(model)
    if isinstance(learner, Fitter):  # owlearnerwidget: Fitter ใช้ preprocessor ค่าเริ่มต้นร่วมด้วย
        learner.use_default_preprocessors = True
    return learner


def cfg_text(cfg):
    return json.dumps({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--models", default=",".join(SHORT))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="ใช้เฉพาะ n แถวแรก (ทดลองเท่านั้น)")
    ap.add_argument("--grid", choices=["main", "ext", "ext2"], default="main",
                    help="main = ช่วงค้นหาหลัก 8 ชุด, ext = ช่วงที่ขยายตามกฎขอบช่วง (ขั้นที่ 1b), "
                         "ext2 = ขยายรอบสุดท้าย NN ชั้นซ่อน 4, 8 (ขั้นที่ 1c)")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    scenarios = [s.strip() for s in args.scenarios.split(",")]
    models = [SHORT.get(m.strip(), m.strip()) for m in args.models.split(",")]

    if Orange.version.version != "3.40.0" or tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8):
        print(f"คำเตือน: กำลังใช้ Orange {Orange.version.version} กับ scikit-learn {sklearn.__version__} "
              "ซึ่งต่างจากที่ใช้ในบทความ (Orange 3.40.0 + scikit-learn 1.5.2) "
              "และ scikit-learn ตั้งแต่ 1.8 เปลี่ยนวิธีรับค่า penalty ของ Logistic Regression "
              "ให้รันด้วย Python ที่มากับ Orange ตัวเดียวกับที่ใช้ทำบทความ", flush=True)
    full = Table.from_file(args.train_csv)
    if args.limit:
        full = full[:args.limit]
    dom = full.domain
    assert "stability_score" not in sum(SCENARIOS.values(), []), "stability_score ห้ามเป็นตัวแปรนำเข้า"

    res_path = os.path.join(args.out_dir, "tuning_cv_results.csv")
    fields = ["scenario", "model", "config_id", "params", "cv_ca", "cv_ca_sd_folds", "n_train", "folds",
              "fit_seconds", "finished_at"]
    done = set()
    if os.path.exists(res_path):
        with open(res_path, encoding="utf-8-sig") as fh:
            done = {(r["scenario"], r["model"], int(r["config_id"])) for r in csv.DictReader(fh)}
    new_file = not os.path.exists(res_path)
    out = open(res_path, "a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(out, fieldnames=fields)
    if new_file:
        writer.writeheader()

    with open(os.path.join(args.out_dir, "tuning_run_log.txt"), "a", encoding="utf-8") as log:
        log.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Orange {Orange.version.version}, scikit-learn "
                  f"{sklearn.__version__}, Python {platform.python_version()}, {platform.platform()}; "
                  f"file={os.path.basename(args.train_csv)} rows={len(full)} folds={args.folds} "
                  f"grid={args.grid} scenarios={scenarios} models={models}\n")

    cv = CrossValidation(k=args.folds, stratified=True, random_state=42)  # เหมือน Test and Score
    for s in scenarios:
        feats = SCENARIOS[s]
        assert len(feats) == EXPECTED_N[s], (s, len(feats))
        data = full.transform(Domain([dom[f] for f in feats], dom[TARGET]))
        for m in models:
            if args.grid == "main":
                configs = list(enumerate(GRIDS[m], start=1))
            elif args.grid == "ext2":  # ขั้นที่ 1c: รหัสชุดค่าต่อจากช่วงหลักและขั้นที่ 1b
                configs = list(enumerate(EXT2_GRIDS[m], start=len(GRIDS[m]) + len(EXT_GRIDS[m]) + 1))
            else:  # ขั้นที่ 1b: รหัสชุดค่าต่อจากช่วงหลัก (9, 10, ...)
                configs = list(enumerate(EXT_GRIDS[m], start=len(GRIDS[m]) + 1))
                if m == "Random Forest":
                    from Orange.classification import RandomForestLearner as _RF
                    p = len(_RF().preprocess(data).domain.attributes)  # จำนวนคอลัมน์ที่ RF เห็นจริง
                    seen, capped = set(), []
                    for i, cfg in configs:
                        mf = p if cfg["max_features"] == "all" else min(cfg["max_features"], p)
                        if (mf, cfg["min_split"]) in seen:
                            continue  # ค่าซ้ำหลังตัดไม่ให้เกินจำนวนคอลัมน์
                        seen.add((mf, cfg["min_split"]))
                        capped.append((i, dict(cfg, max_features=mf)))
                    configs = capped
            for i, cfg in configs:
                if (s, m, i) in done:
                    continue
                t0 = time.time()
                res = cv(data, [make_learner(m, cfg)])
                ca = float(CA(res)[0])
                fold_ca = [float(np.mean(res.predicted[0][f] == res.actual[f])) for f in res.folds]
                row = dict(scenario=s, model=m, config_id=i, params=cfg_text(cfg), cv_ca=round(ca, 5),
                           cv_ca_sd_folds=round(float(np.std(fold_ca, ddof=1)), 5), n_train=len(data),
                           folds=args.folds, fit_seconds=round(time.time() - t0, 1),
                           finished_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
                writer.writerow(row)
                out.flush()
                print(f"{s:4} {m:20} #{i} CA={ca:.4f} ({row['fit_seconds']} s) {row['params']}", flush=True)
    out.close()

    # ---------------- เลือกชุดค่า ----------------
    with open(res_path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    chosen = []
    for s in SCENARIOS:
        for m in GRIDS:
            cand = sorted((r for r in rows if r["scenario"] == s and r["model"] == m), key=lambda r: int(r["config_id"]))
            if len(cand) < len(GRIDS[m]):
                continue  # ยังรันไม่ครบ ไม่เลือก
            best = max(float(r["cv_ca"]) for r in cand)
            pick = next(r for r in cand if float(r["cv_ca"]) >= best - 0.001)  # ต่างไม่เกิน 0.1 จุด → ค่าที่อยู่ก่อน
            chosen.append({**pick, "best_cv_ca": best})
    sel_path = os.path.join(args.out_dir, "selected_configs.csv")
    with open(sel_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields + ["best_cv_ca"])
        w.writeheader()
        w.writerows(chosen)
    print(f"\nเลือกแล้ว {len(chosen)} จาก {len(SCENARIOS) * len(GRIDS)} ชุด → {sel_path}")


if __name__ == "__main__":
    main()
