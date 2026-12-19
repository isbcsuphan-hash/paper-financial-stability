"""การทดลองควบคุมสัดส่วนความแปรปรวนที่สังเกตไม่ได้ (financial stability label study)

คำถาม: CA ในผลหลักสูงเกินจริงแค่ไหน เมื่อป้ายกำกับมาจากสูตรตายตัว เทียบกับกรณีที่มีส่วนที่แบบจำลองมองไม่เห็น

ข้อกำหนดที่ตกลงไว้ก่อนรัน (14 ธ.ค. 2569)
  1. คะแนนใหม่ = stability_score + u, u ~ N(0, σ²) และ σ² = ρ/(1−ρ) × Var(stability_score ในชุดฝึก)
     ρ = 0, 0.10, 0.25, 0.50
  2. สุ่ม u แยกกันในชุดฝึกและชุดทดสอบ ตัดระดับทั้งสองชุดด้วยเทอร์ไทล์ของคะแนนใหม่ในชุดฝึก
     ตัวแปรนำเข้าใช้ S3 (ไม่มีอัตราส่วน) ตามแผนที่กำหนดไว้ก่อนรัน
  3. Logistic Regression, Random Forest, Neural Network ใช้ค่าที่ล็อกไว้ของ S3 (selected_configs.csv) ไม่ปรับค่าใหม่
  4. ตรวจที่ ρ = 0: ป้ายกำกับต้องตรงไฟล์ 100% และ test CA ต้องตรง test_metrics_v2.csv ไม่ตรงให้หยุด
  5. เพดานของแต่ละ ρ: กฎของเบย์เมื่อรู้ stability_score เดิม (S3 คำนวณได้ครบ) และรู้ σ
     P(ระดับ | s) จากการแจกแจงปกติของ u รายงานทั้งค่าคาดหมายและค่าที่ได้จริงบนชุดทดสอบ
  6. u 5 ชุด (ค่าสุ่มคงที่ 1–5) ต่อ ρ > 0 รายงานค่าเฉลี่ย ± SD
  7. เป็นการบรรยาย ไม่มีเกณฑ์ผ่าน/ไม่ผ่าน ค่า ρ เป็นค่าจำลอง ไม่ใช่ค่าประมาณของข้อมูลจริง

วิธีรัน (วางไว้โฟลเดอร์ แก้ไขรอบ1 เดียวกับ tune_orange.py และ evaluate_orange.py):
  & $py m2_controlled_experiment.py "ป้ายกำกับใหม่" "ผลรันใหม่"
  ตัวเลือก: --seeds 5   --limit 3000 (ทดลองเท่านั้น ห้ามใช้ผลที่ได้)
  รันต่อจากที่ค้างได้: รันคำสั่งเดิมซ้ำ สคริปต์จะข้ามแถวที่มีผลแล้ว

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่ (ไม่แก้ไฟล์ผลเดิม)
  controlled_experiment.csv          ผลรายแถว (ρ × ค่าสุ่ม × แบบจำลอง)
  controlled_experiment_summary.csv  ค่าเฉลี่ย ± SD ต่อ ρ และแบบจำลอง พร้อมเพดาน
  m2_run_log.txt                     เวอร์ชันซอฟต์แวร์ เวลา และผลตรวจข้อ 4
"""
import argparse
import csv
import importlib.util
import json
import os
import platform
import time
from datetime import datetime

import numpy as np
import Orange
import sklearn
from Orange.data import Table
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load("tune_orange")
E = _load("evaluate_orange")
ORDER = ["Unstable", "Moderate", "Stable"]
MODELS = ["Logistic Regression", "Random Forest", "Neural Network"]
RHOS = [0.0, 0.10, 0.25, 0.50]
SCEN = "S3"


def labels(score, q1, q2):
    return np.where(score <= q1, "Unstable", np.where(score <= q2, "Moderate", "Stable"))


def with_labels(table, dom, lab):
    """ตาราง S3 ที่เปลี่ยนเฉพาะป้ายกำกับ (โดเมนเดิมทุกอย่าง)"""
    t = table.transform(dom)
    vals = list(dom.class_var.values)
    y = np.array([vals.index(v) for v in lab], dtype=float)
    return Table.from_numpy(dom, t.X, y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="ทดลองเท่านั้น: ใช้ n แถวแรก ห้ามใช้ผลที่ได้")
    args = ap.parse_args()
    if Orange.version.version != "3.40.0" or sklearn.__version__ != "1.5.2":
        print(f"คำเตือน: Orange {Orange.version.version} / scikit-learn {sklearn.__version__} "
              "ไม่ตรงกับที่ใช้ในขั้นที่ 1–2 (3.40.0 / 1.5.2)", flush=True)
    log = [f"[{datetime.now():%Y-%m-%d %H:%M:%S}] M2 Orange {Orange.version.version}, scikit-learn "
           f"{sklearn.__version__}, Python {platform.python_version()}, {platform.platform()}; "
           f"seeds={args.seeds} limit={args.limit}"]

    sel = E.load_selected(os.path.join(args.out_dir, "selected_configs.csv"))
    params = json.load(open(os.path.join(args.label_dir, "label_parameters.json"), encoding="utf-8"))
    train_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_train.csv"))
    test_full = Table.from_file(os.path.join(args.label_dir, "finance_stability_test.csv"))
    if args.limit:
        train_full, test_full = train_full[:args.limit], test_full[:args.limit]
    ref = {}
    with open(os.path.join(args.out_dir, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r["scenario"] == SCEN:
                ref[r["model"]] = float(r["test_ca"])

    def score(tbl):
        return np.asarray(tbl.get_column("stability_score"), dtype=float)

    def file_labels(tbl):
        v = tbl.domain[T.TARGET]
        return np.array([v.values[int(x)] for x in tbl.get_column(T.TARGET)], dtype=object)

    s_tr, s_te = score(train_full), score(test_full)
    var_s = float(np.var(s_tr, ddof=1))
    dom = E.subset(train_full, SCEN)
    assert "stability_score" not in [a.name for a in dom.attributes]
    q1_0, q2_0 = params["tertile_cuts_from_train"]["q1"], params["tertile_cuts_from_train"]["q2"]
    if not args.limit:
        for name, s, tbl in [("ชุดฝึก", s_tr, train_full), ("ชุดทดสอบ", s_te, test_full)]:
            agree = float(np.mean(labels(s, q1_0, q2_0) == file_labels(tbl)))
            log.append(f"ตรวจ ρ = 0: ป้ายกำกับจาก stability_score ตรงไฟล์ ({name}) {100 * agree:.3f}%")
            assert agree == 1.0, "ป้ายกำกับที่ ρ = 0 ไม่ตรงไฟล์ หยุดรัน"

    path = os.path.join(args.out_dir, "controlled_experiment.csv" if not args.limit
                        else "controlled_experiment_ทดลอง_ห้ามใช้.csv")
    fields = ["rho", "seed", "model", "sigma_u", "q1", "q2", "test_ca", "ci_low", "ci_high", "train_ca",
              "ceiling_realized", "ceiling_expected", "pct_of_ceiling", "label_agree_with_rho0_test",
              "fit_seconds", "finished_at"]
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8-sig") as fh:
            done = {(float(r["rho"]), int(r["seed"]), r["model"]) for r in csv.DictReader(fh)}
    new = not os.path.exists(path)
    fh = open(path, "a", newline="", encoding="utf-8-sig")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()

    for rho in RHOS:
        seeds = [0] if rho == 0 else list(range(1, args.seeds + 1))
        for seed in seeds:
            if all((rho, seed, m) in done for m in MODELS):
                continue
            if rho == 0:
                sigma, q1, q2 = 0.0, q1_0, q2_0
                n_tr, n_te = s_tr, s_te
            else:
                sigma = float(np.sqrt(rho / (1 - rho) * var_s))
                rs = np.random.RandomState(1000 * seed + int(round(100 * rho)))
                n_tr = s_tr + rs.normal(0, sigma, len(s_tr))
                n_te = s_te + rs.normal(0, sigma, len(s_te))
                q1, q2 = float(np.quantile(n_tr, 1 / 3)), float(np.quantile(n_tr, 2 / 3))
            y_tr, y_te = labels(n_tr, q1, q2), labels(n_te, q1, q2)
            # เพดาน: กฎของเบย์เมื่อรู้ stability_score เดิมและ σ
            if sigma == 0:
                probs = np.stack([(s_te <= q1), (s_te > q1) & (s_te <= q2), (s_te > q2)], 1).astype(float)
            else:
                c1, c2 = norm.cdf((q1 - s_te) / sigma), norm.cdf((q2 - s_te) / sigma)
                probs = np.stack([c1, c2 - c1, 1 - c2], 1)
            bayes = np.array(ORDER)[probs.argmax(1)]
            ceil_real = float(np.mean(bayes == y_te))
            ceil_exp = float(probs.max(1).mean())
            agree0 = float(np.mean(y_te == labels(s_te, q1_0, q2_0)))
            tr, te = with_labels(train_full, dom, y_tr), with_labels(test_full, dom, y_te)
            vals = list(dom.class_var.values)
            for m in MODELS:
                if (rho, seed, m) in done:
                    continue
                t0 = time.time()
                model = T.make_learner(m, sel[(SCEN, m)]["cfg"])(tr)
                pred = np.array([vals[int(v)] for v in model(te)])
                pred_tr = np.array([vals[int(v)] for v in model(tr)])
                ca = float(np.mean(pred == y_te))
                lo, hi = E.wilson(ca, len(y_te))
                if rho == 0 and not args.limit and abs(ca - ref[m]) > 1e-4:
                    raise SystemExit(f"ρ = 0 {m}: test CA {ca:.5f} ไม่ตรง test_metrics_v2.csv {ref[m]:.5f} หยุดรัน")
                row = dict(rho=rho, seed=seed, model=m, sigma_u=round(sigma, 5), q1=round(q1, 5), q2=round(q2, 5),
                           test_ca=round(ca, 5), ci_low=round(lo, 5), ci_high=round(hi, 5),
                           train_ca=round(float(np.mean(pred_tr == y_tr)), 5), ceiling_realized=round(ceil_real, 5),
                           ceiling_expected=round(ceil_exp, 5), pct_of_ceiling=round(ca / ceil_real, 4),
                           label_agree_with_rho0_test=round(agree0, 5), fit_seconds=round(time.time() - t0, 1),
                           finished_at=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
                w.writerow(row)
                fh.flush()
                print(f"ρ={rho:.2f} seed={seed} {m:20} test CA={ca:.4f} เพดาน={ceil_real:.4f} "
                      f"(คาดหมาย {ceil_exp:.4f}) {row['fit_seconds']} s", flush=True)
    fh.close()
    if not args.limit:
        log.append("ตรวจ ρ = 0: test CA ของ LR, RF, NN ตรง test_metrics_v2.csv")

    # ---------- สรุป ----------
    with open(path, encoding="utf-8-sig") as f2:
        rows = list(csv.DictReader(f2))
    summ = []
    for rho in RHOS:
        rr = [r for r in rows if float(r["rho"]) == rho]
        if not rr:
            continue
        cr = sorted({(r["seed"], float(r["ceiling_realized"]), float(r["ceiling_expected"])) for r in rr})
        creal = [c[1] for c in cr]
        cexp = [c[2] for c in cr]
        for m in MODELS:
            v = [float(r["test_ca"]) for r in rr if r["model"] == m]
            p = [float(r["pct_of_ceiling"]) for r in rr if r["model"] == m]
            sd = lambda x: round(float(np.std(x, ddof=1)), 5) if len(x) > 1 else 0.0
            summ.append(dict(rho=rho, model=m, n_seeds=len(v), mean_test_ca=round(float(np.mean(v)), 5),
                             sd_test_ca=sd(v), mean_ceiling_realized=round(float(np.mean(creal)), 5),
                             sd_ceiling_realized=sd(creal), mean_ceiling_expected=round(float(np.mean(cexp)), 5),
                             mean_pct_of_ceiling=round(float(np.mean(p)), 4)))
            log.append(f"ρ={rho:.2f} {m}: test CA {100 * np.mean(v):.2f} ± {100 * float(sd(v)):.2f} "
                       f"เพดาน {100 * np.mean(creal):.2f} (n={len(v)})")
    spath = os.path.join(os.path.dirname(path), os.path.basename(path).replace(".csv", "_summary.csv"))
    with open(spath, "w", newline="", encoding="utf-8-sig") as f3:
        w = csv.DictWriter(f3, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    with open(os.path.join(args.out_dir, "m2_run_log.txt"), "a", encoding="utf-8") as f4:
        f4.write("\n".join(log) + "\n")
    print("\n".join(log))
    print(f"\nบันทึก {path} และ {spath}")


if __name__ == "__main__":
    main()
