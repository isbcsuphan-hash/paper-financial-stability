"""ขั้นที่ 2–3 ของแผนการทดลอง: ประเมินบนชุดทดสอบครั้งเดียว สถิติ และเพดานทางทฤษฎี

รันหลังขั้นที่ 1 (และ 1b ถ้ามี) เสร็จแล้วเท่านั้น สคริปต์อ่านชุดค่าที่ล็อกไว้ใน selected_configs.csv
แล้วใช้ learner ตัวเดียวกับ tune_orange.py (ต้องวางไฟล์ไว้โฟลเดอร์เดียวกัน)

สองช่วง
  --phase test     (ค่าเริ่มต้น) ฝึก 30 แบบจำลองบนชุดฝึกทั้งหมด ประเมินบนชุดทดสอบครั้งเดียว
                   ได้ CA + Wilson 95% CI, Recall รายคลาส, QWK, Brier, CA บนชุดฝึก,
                   McNemar กลุ่ม A และ B (ปรับ Holm), เพดานทางทฤษฎี, การลู่เข้าของ Neural Network
  --phase repeats  รันซ้ำ 10 ครั้งบนชุดฝึก (สุ่ม 80% แบบแบ่งชั้น, random_state 42 เหมือน Test and Score)
                   ได้ค่าเฉลี่ย ± SD ใช้เวลานาน รันต่อจากที่ค้างได้

วิธีรัน
  python evaluate_orange.py <โฟลเดอร์ป้ายกำกับใหม่> <โฟลเดอร์ผลรันใหม่>
  python evaluate_orange.py <โฟลเดอร์ป้ายกำกับใหม่> <โฟลเดอร์ผลรันใหม่> --phase repeats
"""
import argparse
import csv
import importlib.util
import json
import os
import pickle
import platform
from datetime import datetime

import numpy as np
import Orange
import sklearn
from Orange.data import Domain, Table
from Orange.evaluation import CA, ShuffleSplit
from scipy.stats import chi2
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("tune_orange", os.path.join(HERE, "tune_orange.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

ORDER = ["Unstable", "Moderate", "Stable"]
MODELS = ["Tree", "Random Forest", "Logistic Regression", "kNN", "Neural Network"]
SCEN = list(T.SCENARIOS)
FAMILY_B_PAIRS = [("S1", "S2"), ("S1", "S3"), ("S3", "S3p"), ("S3", "S4"), ("S4", "S5")]
Z = 1.959964


def load_selected(path):
    with open(path, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    sel = {}
    for r in rows:
        cfg = json.loads(r["params"])
        if "hidden" in cfg:
            cfg["hidden"] = tuple(cfg["hidden"])
        sel[(r["scenario"], r["model"])] = dict(cfg=cfg, cv_ca=float(r["cv_ca"]), config_id=int(r["config_id"]))
    missing = [(s, m) for s in SCEN for m in MODELS if (s, m) not in sel]
    assert not missing, f"selected_configs.csv ยังไม่ครบ: {missing}"
    return sel


def wilson(p, n):
    c = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return c - h, c + h


def mcnemar(ok_a, ok_b):
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return b, c, stat, float(chi2.sf(stat, 1))


def holm(p):
    p = np.asarray(p, dtype=float)
    out, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def subset(full, scenario):
    feats = T.SCENARIOS[scenario]
    return Domain([full.domain[f] for f in feats], full.domain[T.TARGET])


# ---------------- เพดานทางทฤษฎีจากป้ายกำกับใหม่ ----------------
def ceilings(train_csv, test_csv, params_json):
    import pandas as pd
    P = json.load(open(params_json, encoding="utf-8"))
    tr = pd.read_csv(train_csv, keep_default_na=False)
    te = pd.read_csv(test_csv, keep_default_na=False)
    mm = P["min_max_from_train"]
    q1, q2 = P["tertile_cuts_from_train"]["q1"], P["tertile_cuts_from_train"]["q2"]
    dti_sorted = np.sort(tr["debt_to_income_ratio"].to_numpy(float))

    def scale(x, col):
        return np.clip((x - mm[col]["min"]) / (mm[col]["max"] - mm[col]["min"]), 0, 1)

    def p_d(x):
        less = np.searchsorted(dti_sorted, x, side="left")
        return (less + 0.5 * (np.searchsorted(dti_sorted, x, side="right") - less)) / len(dti_sorted)

    def label(score):
        return np.where(score <= q1, "Unstable", np.where(score <= q2, "Moderate", "Stable"))

    inc, exp_ = te["monthly_income_usd"].to_numpy(float), te["monthly_expenses_usd"].to_numpy(float)
    S = scale((inc - exp_) / inc, "surplus_ratio")
    V = scale(np.round(te["savings_usd"].to_numpy(float) / (inc * 12), 2), "savings_to_income_ratio")
    D = p_d(np.round(te["monthly_emi_usd"].to_numpy(float) / inc, 2))
    C = scale(te["credit_score"].to_numpy(float), "credit_score")
    y = te["financial_stability"].to_numpy()
    out = {}
    # S1–S3′: ข้อมูลพอคำนวณดัชนีได้ครบ (อัตราส่วนคำนวณซ้ำจากตัวเลขดิบได้ตรงกับคอลัมน์ของชุดข้อมูล 100%)
    full_ok = float(np.mean(label(30 * S + 25 * V + 25 * C + 20 * (1 - D)) == y))
    for s in ["S1", "S2", "S3", "S3p"]:
        out[s] = full_ok
    # S4: ไม่รู้ credit_score → กฎของเบย์ด้วยการแจกแจงของ C′ ในชุดฝึก
    K = 30 * S + 25 * V + 20 * (1 - D)
    grid = 25 * scale(tr["credit_score"].to_numpy(float), "credit_score")
    probs = np.array([[np.mean(k + grid <= q1), np.mean((k + grid > q1) & (k + grid <= q2)), np.mean(k + grid > q2)]
                      for k in K])
    out["S4"] = float(np.mean(np.array(ORDER)[probs.argmax(1)] == y))
    out["S4_expected"] = float(probs.max(1).mean())
    # S5: ไม่มีข้อมูลการเงิน → ทายคลาสเดียวทั้งหมด ใช้สัดส่วนคลาสที่มากที่สุดในชุดทดสอบเป็นขอบบน
    out["S5"] = float(max(np.mean(y == c) for c in ORDER))
    return out


def phase_test(args, sel, train_full, test_full, out_dir):
    pred_dir = os.path.join(out_dir, "predictions_v2")
    model_dir = os.path.join(out_dir, "models_v2")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    ceil = ceilings(os.path.join(args.label_dir, "finance_stability_train.csv"),
                    os.path.join(args.label_dir, "finance_stability_test.csv"),
                    os.path.join(args.label_dir, "label_parameters.json"))
    tvar = test_full.domain[T.TARGET]
    y_test = np.array([tvar.values[int(v)] for v in test_full.get_column(tvar)], dtype=object)
    ids = [str(v) for v in test_full.get_column("user_id")]
    ordmap = {c: i for i, c in enumerate(ORDER)}
    correct, metrics, confusion = {}, [], []
    for s in SCEN:
        dom = subset(train_full, s)
        tr, te = train_full.transform(dom), test_full.transform(dom)
        cls_vals = list(dom.class_var.values)
        y_tr = np.array([cls_vals[int(v)] for v in tr.Y])
        pred_cols = {"user_id": ids, "financial_stability": list(y_test)}
        for m in MODELS:
            info = sel[(s, m)]
            model = T.make_learner(m, info["cfg"])(tr)
            yv, pr = model(te, model.ValueProbs)
            pred = np.array([cls_vals[int(v)] for v in yv])
            pred_tr = np.array([cls_vals[int(v)] for v in model(tr)])
            ok = pred == y_test
            correct[(s, m)] = ok
            ca = float(ok.mean())
            lo, hi = wilson(ca, len(ok))
            onehot = np.array([[1.0 if y == c else 0.0 for c in cls_vals] for y in y_test])
            brier = float(np.mean(np.sum((pr - onehot) ** 2, axis=1)))
            qwk = cohen_kappa_score([ordmap[v] for v in y_test], [ordmap[v] for v in pred], weights="quadratic")
            row = dict(scenario=s, model=m, config_id=info["config_id"], params=json.dumps(info["cfg"], default=list),
                       cv_ca=round(info["cv_ca"], 5), test_ca=round(ca, 5), ci_low=round(lo, 5), ci_high=round(hi, 5),
                       train_ca=round(float(np.mean(pred_tr == y_tr)), 5), qwk=round(float(qwk), 4),
                       brier=round(brier, 5), ceiling=round(ceil[s], 5), pct_of_ceiling=round(ca / ceil[s], 4))
            for c in ORDER:
                row[f"recall_{c}"] = round(float(np.mean(pred[y_test == c] == c)), 4)
            row["unstable_stable_swaps"] = int(np.sum(((y_test == "Unstable") & (pred == "Stable")) |
                                                      ((y_test == "Stable") & (pred == "Unstable"))))
            skl = getattr(model, "skl_model", None)
            if m == "Neural Network" and skl is not None:
                row["nn_n_iter"] = int(skl.n_iter_)
                row["nn_converged"] = bool(skl.n_iter_ < skl.max_iter)
                with open(os.path.join(model_dir, f"{s}_Neural_Network.pkcls"), "wb") as fh:
                    pickle.dump(model, fh)
            if m == "Logistic Regression" and skl is not None:
                row["lr_form"] = f"multi_class={getattr(skl, 'multi_class', '?')}, solver={skl.solver}, coef_shape={skl.coef_.shape}"
            metrics.append(row)
            for a in ORDER:
                for p in ORDER:
                    confusion.append(dict(scenario=s, model=m, actual=a, predicted=p,
                                          n=int(np.sum((y_test == a) & (pred == p)))))
            pred_cols[m] = list(pred)
            for j, c in enumerate(cls_vals):
                pred_cols[f"{m} P({c})"] = [round(float(x), 5) for x in pr[:, j]]
            print(f"{s:4} {m:20} test CA={ca:.4f} [{lo:.4f}, {hi:.4f}] train CA={row['train_ca']:.4f} "
                  f"ceiling={ceil[s]:.4f}", flush=True)
        with open(os.path.join(pred_dir, f"{s}_test_predictions_v2.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            keys = list(pred_cols)
            w.writerow(keys)
            w.writerows(zip(*[pred_cols[k] for k in keys]))
        # แบบจำลองของเว็บแอป: แบบที่ CA จาก CV สูงสุดใน S3′
        if s == "S3p":
            best_m = max(MODELS, key=lambda mm: sel[(s, mm)]["cv_ca"])
            app_model = T.make_learner(best_m, sel[(s, best_m)]["cfg"])(tr)
            with open(os.path.join(model_dir, f"S3p_model_v2_{best_m.replace(' ', '_')}.pkcls"), "wb") as fh:
                pickle.dump(app_model, fh)

    # ---------------- McNemar ----------------
    tests = []
    for s in SCEN:  # กลุ่ม A: แบบอ้างอิง = CA จาก CV สูงสุด (เลือกในขั้นที่ 1 ไม่ใช่จากชุดทดสอบ)
        ref = max(MODELS, key=lambda mm: sel[(s, mm)]["cv_ca"])
        for m in MODELS:
            if m != ref:
                b, c, st, p = mcnemar(correct[(s, ref)], correct[(s, m)])
                tests.append(dict(family="A", scenario=s, compare=f"{ref} vs {m}", b=b, c=c, chi2=round(st, 3), p=p))
    for a, bb in FAMILY_B_PAIRS:  # กลุ่ม B: แบบจำลองเดียวกันข้ามสถานการณ์
        for m in MODELS:
            b, c, st, p = mcnemar(correct[(a, m)], correct[(bb, m)])
            tests.append(dict(family="B", scenario=f"{a}-{bb}", compare=m, b=b, c=c, chi2=round(st, 3), p=p))
    for fam in ["A", "B"]:
        idx = [i for i, t in enumerate(tests) if t["family"] == fam]
        for i, ph in zip(idx, holm([tests[i]["p"] for i in idx])):
            tests[i]["p_holm"] = float(ph)
    for t in tests:
        t["p"], t["p_holm"] = float(f"{t['p']:.3g}"), float(f"{t['p_holm']:.3g}")
        t["significant_0.05"] = t["p_holm"] < 0.05

    def write(name, rows):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out_dir, name), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    write("test_metrics_v2.csv", metrics)
    write("mcnemar_v2.csv", tests)
    write("confusion_v2.csv", confusion)
    with open(os.path.join(out_dir, "ceilings_v2.json"), "w", encoding="utf-8") as fh:
        json.dump(ceil, fh, indent=2)
    print(f"\nบันทึก test_metrics_v2.csv, mcnemar_v2.csv ({len(tests)} การทดสอบ), confusion_v2.csv, ceilings_v2.json")


def phase_repeats(args, sel, train_full, out_dir):
    path = os.path.join(out_dir, "repeat_runs_v2.csv")
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as fh:
            done = {(r["scenario"], r["model"]) for r in csv.DictReader(fh)}
    new = not os.path.exists(path)
    fh = open(path, "a", newline="", encoding="utf-8-sig")
    fields = ["scenario", "model", "config_id", "mean_ca", "sd_ca", "min_ca", "max_ca", "per_resample_ca", "finished_at"]
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    sampler = ShuffleSplit(n_resamples=args.repeats, train_size=0.8, stratified=True, random_state=42)
    scen = [s.strip() for s in args.scenarios.split(",")] if args.scenarios else SCEN
    for s in scen:
        tr = train_full.transform(subset(train_full, s))
        for m in MODELS:
            if (s, m) in done:
                continue
            res = sampler(tr, [T.make_learner(m, sel[(s, m)]["cfg"])])
            cas = [float(np.mean(res.predicted[0][f] == res.actual[f])) for f in res.folds]
            w.writerow(dict(scenario=s, model=m, config_id=sel[(s, m)]["config_id"], mean_ca=round(np.mean(cas), 5),
                            sd_ca=round(float(np.std(cas, ddof=1)), 5), min_ca=round(min(cas), 5),
                            max_ca=round(max(cas), 5), per_resample_ca=json.dumps([round(c, 5) for c in cas]),
                            finished_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}"))
            fh.flush()
            print(f"{s:4} {m:20} mean CA={np.mean(cas):.4f} SD={np.std(cas, ddof=1):.4f}", flush=True)
    fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir", help="โฟลเดอร์ ป้ายกำกับใหม่")
    ap.add_argument("out_dir", help="โฟลเดอร์ ผลรันใหม่ (มี selected_configs.csv)")
    ap.add_argument("--phase", choices=["test", "repeats"], default="test")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--limit", type=int, default=0, help="ทดลองเท่านั้น: ใช้ n แถวแรกของชุดฝึกและชุดทดสอบ")
    args = ap.parse_args()
    if Orange.version.version != "3.40.0" or sklearn.__version__ != "1.5.2":
        print(f"คำเตือน: Orange {Orange.version.version} / scikit-learn {sklearn.__version__} "
              "ไม่ตรงกับที่ใช้ในขั้นที่ 1 (3.40.0 / 1.5.2)", flush=True)
    sel = load_selected(os.path.join(args.out_dir, "selected_configs.csv"))
    train_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_train.csv"))
    test_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_test.csv"))
    if args.limit:
        train_full, test_full = train_full[:args.limit], test_full[:args.limit]
    with open(os.path.join(args.out_dir, "evaluate_run_log.txt"), "a", encoding="utf-8") as log:
        log.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] phase={args.phase} Orange {Orange.version.version}, "
                  f"scikit-learn {sklearn.__version__}, Python {platform.python_version()}, {platform.platform()}; "
                  f"train={len(train_full)} test={len(test_full)} limit={args.limit}\n")
    if args.phase == "test":
        phase_test(args, sel, train_full, test_full, args.out_dir)
    else:
        phase_repeats(args, sel, train_full, args.out_dir)


if __name__ == "__main__":
    main()
