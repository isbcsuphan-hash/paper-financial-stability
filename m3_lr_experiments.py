"""ทดสอบกลไกที่ทำให้ Logistic Regression ตกเมื่อไม่มีอัตราส่วน
(financial stability label study)

สมมติฐานที่ทดสอบ: LR สร้างอัตราส่วน (การหาร) และการแปลงไม่เชิงเส้น (P_D) เองไม่ได้
  M3-ก  LR ค่าที่ล็อกไว้ของ S3 + log(monthly_income_usd), log(monthly_expenses_usd), log(savings_usd),
        log(monthly_emi_usd + 1)   เทียบกับ LR เดิมใน S3
  M3-ข  LR ค่าที่ล็อกไว้ของ S1 + คอลัมน์ P_D (อันดับเปอร์เซ็นไทล์ของ debt_to_income_ratio เทียบกับชุดฝึก)
        เทียบกับ LR เดิมใน S1

ข้อกำหนดที่ตกลงไว้ก่อนรัน (14 ธ.ค. 2569)
  1. ใช้ค่า LR ที่ล็อกไว้จาก selected_configs.csv ไม่ปรับค่าใหม่
  2. รายงาน CV 5 ส่วนบนชุดฝึก และ test CA พร้อม Wilson 95% CI ชุดทดสอบใช้เพื่ออธิบายเท่านั้น
  3. เทียบกับ LR เดิมในสถานการณ์เดียวกันด้วย McNemar แบบปรับความต่อเนื่อง 2 การทดสอบ ปรับ Holm (กลุ่ม C)
  4. เกณฑ์ "สมมติฐานได้รับการสนับสนุน" (ประกาศล่วงหน้า): CA ของ LR ที่เพิ่มตัวแปรดีกว่า LR เดิมและ p_holm < 0.05
     และปิดช่องว่างระหว่าง LR เดิมกับ Neural Network (test CA ใน test_metrics_v2.csv) ได้ตั้งแต่ 50% ขึ้นไป
     ถ้าไม่ผ่านเกณฑ์ ให้รายงานว่าสมมติฐานไม่ได้รับการสนับสนุน
  5. M3-ข: P_D เป็นส่วนหนึ่งของสูตรสร้างป้ายกำกับ ผลที่ใกล้ 100% แสดงว่า LR ขาดการแปลงแบบไม่เชิงเส้น
     ไม่ใช่ข้อค้นพบเรื่องความมั่นคงทางการเงินจริง

วิธีรัน (ใช้ Python ที่ติดตั้ง Orange 3.40.0 + scikit-learn 1.5.2 ตัวเดียวกับขั้นที่ 1–2
และวางไฟล์นี้ไว้โฟลเดอร์ แก้ไขรอบ1 เดียวกับ tune_orange.py):
  & $py m3_lr_experiments.py "ป้ายกำกับใหม่" "ผลรันใหม่"
  ตัวเลือก: --limit 3000 (ทดลองเท่านั้น ห้ามใช้ผลที่ได้)

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่
  m3_results.csv       ผลของ M3-ก และ M3-ข พร้อมคำตัดสินตามเกณฑ์ข้อ 4
  m3_run_log.txt       เวอร์ชันซอฟต์แวร์ เวลา และผลตรวจความถูกต้องของ P_D
ไม่แก้ไขไฟล์ผลเดิมใดๆ
"""
import argparse
import csv
import importlib.util
import json
import os
import platform
from datetime import datetime

import numpy as np
import Orange
import sklearn
from Orange.data import ContinuousVariable, Domain, Table
from Orange.evaluation import CA, CrossValidation

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("tune_orange")
E = _load("evaluate_orange")
LR = "Logistic Regression"
NN = "Neural Network"


def col(table, name):
    return np.asarray(table.get_column(name), dtype=float)


def percentile_rank_factory(train_dti):
    """สูตรเดียวกับ make_labels.py: (จำนวนที่น้อยกว่า + 0.5 × จำนวนที่เท่ากัน) ÷ จำนวนชุดฝึก"""
    s = np.sort(np.asarray(train_dti, dtype=float))

    def pr(x):
        x = np.asarray(x, dtype=float)
        less = np.searchsorted(s, x, side="left")
        equal = np.searchsorted(s, x, side="right") - less
        return (less + 0.5 * equal) / len(s)
    return pr


def check_pd(train_full, params, pr, log):
    """ตรวจว่า P_D ที่คำนวณในสคริปต์นี้สร้างป้ายกำกับของชุดฝึกคืนได้ (ยืนยันว่าสูตรตรงกับ make_labels.py)"""
    mm = params["min_max_from_train"]

    def sc(x, name):
        return np.clip((x - mm[name]["min"]) / (mm[name]["max"] - mm[name]["min"]), 0, 1)
    score = (30 * sc(col(train_full, "surplus_ratio"), "surplus_ratio")
             + 25 * sc(col(train_full, "savings_to_income_ratio"), "savings_to_income_ratio")
             + 25 * sc(col(train_full, "credit_score"), "credit_score")
             + 20 * (1 - pr(col(train_full, "debt_to_income_ratio"))))
    q1, q2 = params["tertile_cuts_from_train"]["q1"], params["tertile_cuts_from_train"]["q2"]
    lab = np.where(score <= q1, "Unstable", np.where(score <= q2, "Moderate", "Stable"))
    tvar = train_full.domain[T.TARGET]
    y = np.array([tvar.values[int(v)] for v in train_full.get_column(T.TARGET)], dtype=object)
    agree = float(np.mean(lab == y))
    log.append(f"ตรวจ P_D: คำนวณป้ายกำกับชุดฝึกใหม่จากสูตรได้ตรงไฟล์ {100 * agree:.3f}% ของ {len(y):,} แถว")
    # ไฟล์เก็บค่าทศนิยม 6 ตำแหน่ง จึงอาจต่างบ้างที่จุดตัด ถ้าต่ำกว่า 99.9% แปลว่าสูตร P_D ไม่ตรง
    assert agree >= 0.999, f"สูตร P_D ไม่ตรงกับ make_labels.py (ตรงเพียง {agree:.4f}) หยุดรัน"
    return agree


def with_extra(full, scenario, extra):
    """ตารางที่มีตัวแปรของสถานการณ์ + คอลัมน์เพิ่ม extra = {ชื่อ: อาร์เรย์ของค่า (ความยาว = จำนวนแถว)}"""
    base = E.subset(full, scenario)
    t = full.transform(base)
    names = list(extra)
    dom = Domain(list(base.attributes) + [ContinuousVariable(n) for n in names], base.class_var)
    X = np.hstack([t.X, np.column_stack([extra[n] for n in names])])
    return Table.from_numpy(dom, X, t.Y)


def fit_eval(learner, tr, te, y_test, cls_vals):
    model = learner(tr)
    pred = np.array([cls_vals[int(v)] for v in model(te)])
    skl = getattr(model, "skl_model", None)
    form = f"solver={skl.solver}, coef_shape={skl.coef_.shape}" if skl is not None else ""
    return pred, form


def cv_ca(learner, tr):
    cv = CrossValidation(k=5, stratified=True, random_state=42)  # เหมือน Test and Score
    res = cv(tr, [learner])
    fold = [float(np.mean(res.predicted[0][f] == res.actual[f])) for f in res.folds]
    return float(CA(res)[0]), float(np.std(fold, ddof=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--limit", type=int, default=0, help="ทดลองเท่านั้น: ใช้ n แถวแรก ห้ามใช้ผลที่ได้")
    args = ap.parse_args()
    if Orange.version.version != "3.40.0" or sklearn.__version__ != "1.5.2":
        print(f"คำเตือน: Orange {Orange.version.version} / scikit-learn {sklearn.__version__} "
              "ไม่ตรงกับที่ใช้ในขั้นที่ 1–2 (3.40.0 / 1.5.2)", flush=True)
    log = [f"[{datetime.now():%Y-%m-%d %H:%M:%S}] M3 Orange {Orange.version.version}, scikit-learn "
           f"{sklearn.__version__}, Python {platform.python_version()}, {platform.platform()}; limit={args.limit}"]

    sel = E.load_selected(os.path.join(args.out_dir, "selected_configs.csv"))
    train_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_train.csv"))
    test_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_test.csv"))
    params = json.load(open(os.path.join(args.label_dir, "label_parameters.json"), encoding="utf-8"))
    nn_test = {}
    with open(os.path.join(args.out_dir, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["model"] == NN:
                nn_test[r["scenario"]] = float(r["test_ca"])
    base_test_ref = {}
    with open(os.path.join(args.out_dir, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["model"] == LR:
                base_test_ref[r["scenario"]] = float(r["test_ca"])

    pr = percentile_rank_factory(col(train_full, "debt_to_income_ratio"))  # ใช้ชุดฝึกทั้งชุดเสมอ แม้ใช้ --limit
    if not args.limit:
        check_pd(train_full, params, pr, log)
    else:
        log.append("ข้ามการตรวจ P_D เพราะใช้ --limit")
        train_full, test_full = train_full[:args.limit], test_full[:args.limit]

    tvar = test_full.domain[T.TARGET]
    y_test = np.array([tvar.values[int(v)] for v in test_full.get_column(T.TARGET)], dtype=object)

    def logs(tbl):
        inc, exp_, sav, emi = (col(tbl, c) for c in
                               ["monthly_income_usd", "monthly_expenses_usd", "savings_usd", "monthly_emi_usd"])
        assert (inc > 0).all() and (exp_ > 0).all() and (sav > 0).all() and (emi >= 0).all(), \
            "พบค่าที่ log ไม่ได้ (รายได้ รายจ่าย หรือเงินออม ≤ 0)"
        return {"log_monthly_income": np.log(inc), "log_monthly_expenses": np.log(exp_),
                "log_savings": np.log(sav), "log_monthly_emi_plus1": np.log(emi + 1)}

    def pd_col(tbl):
        return {"P_D": pr(col(tbl, "debt_to_income_ratio"))}

    variants = [("M3-ก", "S3", "LR + log ของตัวเลขดิบ (4 คอลัมน์)", logs),
                ("M3-ข", "S1", "LR + P_D", pd_col)]
    rows, ok_new, ok_base = [], {}, {}
    for vid, s, desc, make in variants:
        info = sel[(s, LR)]
        learner = T.make_learner(LR, info["cfg"])
        dom = E.subset(train_full, s)
        cls_vals = list(dom.class_var.values)
        # LR เดิม (ฝึกใหม่ด้วยค่าที่ล็อกไว้ เพื่อให้ McNemar เป็นคู่เดียวกัน) และ LR + ตัวแปรเพิ่ม
        tr0, te0 = train_full.transform(dom), test_full.transform(dom)
        pred0, _ = fit_eval(T.make_learner(LR, info["cfg"]), tr0, te0, y_test, cls_vals)
        tr1, te1 = with_extra(train_full, s, make(train_full)), with_extra(test_full, s, make(test_full))
        pred1, form = fit_eval(learner, tr1, te1, y_test, cls_vals)
        ok0, ok1 = pred0 == y_test, pred1 == y_test
        ok_base[vid], ok_new[vid] = ok0, ok1
        ca0, ca1 = float(ok0.mean()), float(ok1.mean())
        if not args.limit and abs(ca0 - base_test_ref[s]) > 1e-4:
            log.append(f"คำเตือน {vid}: LR เดิมฝึกใหม่ได้ test CA {ca0:.5f} ไม่ตรง test_metrics_v2.csv {base_test_ref[s]:.5f}")
        cv0, sd0 = cv_ca(T.make_learner(LR, info["cfg"]), tr0)
        cv1, sd1 = cv_ca(T.make_learner(LR, info["cfg"]), tr1)
        lo, hi = E.wilson(ca1, len(ok1))
        b, c, st, p = E.mcnemar(ok1, ok0)  # b = ใหม่ถูกแต่เดิมผิด, c = ใหม่ผิดแต่เดิมถูก
        gap = nn_test[s] - ca0
        closed = (ca1 - ca0) / gap if gap > 0 else float("nan")
        rows.append(dict(variant=vid, scenario=s, description=desc, lr_config_id=info["config_id"],
                         lr_params=json.dumps(info["cfg"], default=list), n_features_base=len(dom.attributes),
                         n_features_new=len(tr1.domain.attributes), cv_ca_base=round(cv0, 5), cv_sd_base=round(sd0, 5),
                         cv_ca_new=round(cv1, 5), cv_sd_new=round(sd1, 5), test_ca_base=round(ca0, 5),
                         test_ca_new=round(ca1, 5), ci_low_new=round(lo, 5), ci_high_new=round(hi, 5),
                         delta_pts=round(100 * (ca1 - ca0), 3), nn_test_ca=round(nn_test[s], 5),
                         gap_closed_vs_nn=round(closed, 4), b=b, c=c, chi2=round(st, 3), p=p, lr_form=form))
        print(f"{vid} {s} {desc}: test CA {ca0:.4f} → {ca1:.4f} [{lo:.4f}, {hi:.4f}] "
              f"CV {cv0:.4f} → {cv1:.4f}  b={b} c={c} p={p:.3g} ปิดช่องว่างกับ NN {closed:.1%}", flush=True)

    for r, ph in zip(rows, E.holm([r["p"] for r in rows])):
        r["p_holm"] = float(f"{ph:.3g}")
        r["p"] = float(f"{r['p']:.3g}")
        better = r["test_ca_new"] > r["test_ca_base"]
        r["verdict_rule"] = ("สนับสนุน" if better and r["p_holm"] < 0.05 and r["gap_closed_vs_nn"] >= 0.5
                             else "ไม่สนับสนุน")
    path = os.path.join(args.out_dir, "m3_results.csv" if not args.limit else "m3_results_ทดลอง_ห้ามใช้.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        log.append(f"{r['variant']} {r['scenario']}: test CA {r['test_ca_base']} → {r['test_ca_new']}, "
                   f"p_holm={r['p_holm']}, ปิดช่องว่างกับ NN {r['gap_closed_vs_nn']:.1%} → {r['verdict_rule']}")
    with open(os.path.join(args.out_dir, "m3_run_log.txt"), "a", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"\nบันทึก {path}")


if __name__ == "__main__":
    main()
