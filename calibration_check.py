"""ตรวจการปรับเทียบ (calibration) ของความน่าจะเป็นบนชุดทดสอบ S3′ (financial stability label study)

อ่านความน่าจะเป็นจากไฟล์ทำนายที่ evaluate_orange.py บันทึกไว้แล้ว (ไม่ฝึกแบบจำลองใหม่ ไม่ปรับเทียบใหม่)
  - Brier score แบบรวม 3 ชั้น (ช่วง 0–2) ต้องตรงกับคอลัมน์ brier ใน test_metrics_v2.csv ไม่งั้นหยุด
  - ECE แยกทีละชั้น (one-vs-rest) และ ECE ของชั้นที่ทาย (top-label) ใช้ 10 ช่วงกว้างเท่ากัน
  - reliability diagram 3 แผง (Unstable, Moderate, Stable)
เกณฑ์ที่ประกาศล่วงหน้า (ผู้ใช้ยืนยัน 14 ธ.ค. 2569): ถ้า ECE แยกชั้นของ Neural Network ≤ 0.02 ทุกชั้น
แสดงความน่าจะเป็นในเว็บแอปได้ ถ้าเกิน ให้แสดงเฉพาะระดับและ "มั่นใจสูง/ต่ำ"

วิธีรัน (ที่โฟลเดอร์ แก้ไขรอบ1):
  & $py calibration_check.py "ผลรันใหม่"
  ตัวเลือก: --scenario S3p  --font "TH Sarabun New"  --lang en  --out figure_s_calibration

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่:
  calibration_results.csv   Brier และ ECE ต่อแบบจำลอง
  calibration_bins.csv      ตารางช่วงของ reliability diagram (ทุกแบบจำลอง ทุกชั้น)
  calibration_run_log.txt   บันทึกการรันและผลตามเกณฑ์
  figure_s_calibration.png (300 dpi) และ .pdf  ภาพสำหรับข้อมูลเสริม (Neural Network, RF, LR)
"""
import argparse
import csv
import datetime
import os
import platform
import sys

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["Tree", "Random Forest", "Logistic Regression", "kNN", "Neural Network"]
CLASSES = ["Unstable", "Moderate", "Stable"]  # ลำดับแสดงผล
N_BINS = 10
THRESHOLD = 0.02
PLOT_MODELS = ["Logistic Regression", "Random Forest", "Neural Network"]
LABEL = {"Random Forest": "RF", "Logistic Regression": "LR", "Neural Network": "NN"}
MARKER = {"Random Forest": "^", "Logistic Regression": "D", "Neural Network": "o"}
COLOR = {"Random Forest": "#d95f02", "Logistic Regression": "#7570b3", "Neural Network": "#333333"}
TEXT = {"th": dict(x="ความน่าจะเป็นที่แบบจำลองให้", y="สัดส่วนที่เป็นชั้นนั้นจริง", diag="ปรับเทียบสมบูรณ์"),
        "en": dict(x="Predicted probability", y="Observed frequency", diag="Perfect calibration")}


def bin_index(p):
    return np.minimum((p * N_BINS).astype(int), N_BINS - 1)  # p = 1.0 อยู่ช่วงสุดท้าย


def ece(p, y):
    idx = bin_index(p)
    total = 0.0
    rows = []
    for b in range(N_BINS):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            rows.append((b, 0, None, None))
            continue
        mp, fr = float(p[m].mean()), float(y[m].mean())
        total += n / len(p) * abs(mp - fr)
        rows.append((b, n, mp, fr))
    return total, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--scenario", default="S3p")
    ap.add_argument("--font", default="Tahoma")
    ap.add_argument("--lang", choices=["th", "en"], default="th")
    ap.add_argument("--out", default="figure_s_calibration")
    args = ap.parse_args()
    rd, sc = args.result_dir, args.scenario
    log = []

    def say(s=""):
        print(s)
        log.append(s)

    say(f"ตรวจการปรับเทียบ สถานการณ์ {sc} | วันที่รัน {datetime.datetime.now():%Y-%m-%d %H:%M}")
    say(f"Python {platform.python_version()} | {platform.platform()} | numpy {np.__version__} | matplotlib {matplotlib.__version__}")

    with open(os.path.join(rd, "predictions_v2", f"{sc}_test_predictions_v2.csv"), encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    with open(os.path.join(rd, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        ref = {r["model"]: r for r in csv.DictReader(fh) if r["scenario"] == sc}
    truth = np.array([r["financial_stability"] for r in rows])
    say(f"จำนวนแถวชุดทดสอบ: {len(rows):,}")

    results, bins_out, ok = [], [], True
    per_model_rows = {}
    for m in MODELS:
        P = np.array([[float(r[f"{m} P({c})"]) for c in CLASSES] for r in rows])
        Y = np.array([[t == c for c in CLASSES] for t in truth], dtype=float)
        pred = np.array([r[m] for r in rows])
        brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
        ref_b = float(ref[m]["brier"])
        ref_ca = float(ref[m]["test_ca"])
        ca = float(np.mean(pred == truth))
        if abs(brier - ref_b) > 1e-3 or abs(ca - ref_ca) > 1e-5:
            say(f"!! {m}: Brier {brier:.5f} เทียบไฟล์ {ref_b:.5f} หรือ CA {ca:.5f} เทียบ {ref_ca:.5f} ไม่ตรง หยุด")
            ok = False
            continue
        rec = dict(scenario=sc, model=m, test_ca=round(ca, 5), brier=round(brier, 5), brier_ref=ref_b)
        per_model_rows[m] = {}
        for j, c in enumerate(CLASSES):
            e, br = ece(P[:, j], Y[:, j])
            rec[f"ece_{c}"] = round(e, 5)
            per_model_rows[m][c] = (e, br)
            for b, n, mp, fr in br:
                bins_out.append(dict(scenario=sc, model=m, cls=c, bin=f"{b / N_BINS:.1f}-{(b + 1) / N_BINS:.1f}", n=n,
                                     mean_pred="" if mp is None else round(mp, 5),
                                     observed="" if fr is None else round(fr, 5)))
        conf = P.max(axis=1)
        correct = (np.array(CLASSES)[P.argmax(axis=1)] == truth).astype(float)
        rec["ece_toplabel"] = round(ece(conf, correct)[0], 5)
        rec["max_class_ece"] = round(max(rec[f"ece_{c}"] for c in CLASSES), 5)
        results.append(rec)
        say(f"{m:20s} CA {100 * ca:6.2f}  Brier {brier:.5f} (ไฟล์ {ref_b:.5f})  ECE แยกชั้น "
            + " ".join(f"{c} {rec[f'ece_{c}']:.4f}" for c in CLASSES) + f"  ECE top-label {rec['ece_toplabel']:.4f}")
    if not ok:
        sys.exit(1)

    nn = next(r for r in results if r["model"] == "Neural Network")
    passed = nn["max_class_ece"] <= THRESHOLD
    say()
    say(f"เกณฑ์ (ประกาศล่วงหน้า): ECE แยกชั้นของ Neural Network ≤ {THRESHOLD} ทุกชั้น")
    say(f"ผล: ECE สูงสุดของ NN = {nn['max_class_ece']:.4f} → "
        + ("ผ่าน: แสดงความน่าจะเป็นในเว็บแอปได้" if passed else "ไม่ผ่าน: เว็บแอปแสดงเฉพาะระดับและ มั่นใจสูง/ต่ำ"))
    say("หมายเหตุ: คำนวณจากความน่าจะเป็นที่บันทึกไว้ 5 ทศนิยม ไม่ได้ปรับเทียบใหม่ ไม่ได้ใช้ชุดทดสอบเลือกค่าใด ๆ")

    def write_csv(name, data):
        with open(os.path.join(rd, name), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    write_csv("calibration_results.csv", results)
    write_csv("calibration_bins.csv", bins_out)

    # ภาพ reliability diagram
    plt.rcParams["font.family"] = args.font
    plt.rcParams["font.size"] = 9
    txt = TEXT[args.lang]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    for ax, c in zip(axes, CLASSES):
        ax.plot([0, 1], [0, 1], ls="--", color="0.6", lw=1, label=txt["diag"])
        for m in PLOT_MODELS:
            e, br = per_model_rows[m][c]
            pts = [(mp, fr) for b, n, mp, fr in br if n >= 10]  # ช่วงที่มีไม่ถึง 10 รายไม่แสดง (ค่าแกว่งสูง)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR[m], marker=MARKER[m], ms=3.5, lw=1,
                    label=f"{LABEL[m]} (ECE {e:.3f})")
        ax.set_title(c)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel(txt["x"])
        ax.legend(fontsize=6.5, loc="upper left", frameon=False)
    axes[0].set_ylabel(txt["y"])
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(rd, f"{args.out}.{ext}"), dpi=300)
    say(f"บันทึก calibration_results.csv, calibration_bins.csv, {args.out}.png/.pdf ใน {rd}")

    with open(os.path.join(rd, "calibration_run_log.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
