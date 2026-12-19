"""ภาพที่ 1: ความถูกต้องบนชุดทดสอบเทียบเพดานทางทฤษฎี แยกตามสถานการณ์ (financial stability label study)

แต่ละแผงคือหนึ่งสถานการณ์ จุดคือ test CA ของแต่ละแบบจำลอง เส้นตั้งคือช่วงความเชื่อมั่น 95% แบบ Wilson
เส้นประแนวนอนคือเพดานทางทฤษฎี ตัวเลขทั้งหมดอ่านจาก test_metrics_v2.csv และ ceilings_v2.json เท่านั้น

วิธีรัน (ที่โฟลเดอร์ แก้ไขรอบ1 ใช้ Python ตัวเดียวกับ Orange ซึ่งมี matplotlib อยู่แล้ว):
  & $py make_figure1.py "ผลรันใหม่"
  ตัวเลือก: --font "TH Sarabun New"   (ค่าเริ่มต้น Tahoma ซึ่งมีในทุกเครื่อง Windows และแสดงภาษาไทยได้)
            --lang en                 (ป้ายภาษาอังกฤษ ถ้าวารสารต้องการ)
            --out figure1             (ชื่อไฟล์ ไม่ต้องใส่นามสกุล)

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่: figure1.png (300 dpi) และ figure1.pdf
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["Tree", "Random Forest", "Logistic Regression", "kNN", "Neural Network"]
SHORT = {"Tree": "DT", "Random Forest": "RF", "Logistic Regression": "LR", "kNN": "kNN", "Neural Network": "NN"}
SCEN = ["S1", "S2", "S3", "S3p", "S4", "S5"]
SCEN_LABEL = {"S3p": "S3′"}
TEXT = {
    "th": dict(y="ความถูกต้องบนชุดทดสอบ (%)", ceil="เพดานทางทฤษฎี", point="CA และ CI 95%"),
    "en": dict(y="Test accuracy (%)", ceil="Theoretical ceiling", point="CA with 95% CI"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--font", default="Tahoma")
    ap.add_argument("--lang", choices=["th", "en"], default="th")
    ap.add_argument("--out", default="figure1")
    args = ap.parse_args()
    plt.rcParams["font.family"] = args.font
    plt.rcParams["font.size"] = 9
    txt = TEXT[args.lang]

    rows = {}
    with open(os.path.join(args.result_dir, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows[(r["scenario"], r["model"])] = r
    ceil = json.load(open(os.path.join(args.result_dir, "ceilings_v2.json"), encoding="utf-8"))
    missing = [(s, m) for s in SCEN for m in MODELS if (s, m) not in rows]
    assert not missing, f"test_metrics_v2.csv ไม่ครบ: {missing}"

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, s in zip(axes.flat, SCEN):
        xs = list(range(len(MODELS)))
        ca = [100 * float(rows[(s, m)]["test_ca"]) for m in MODELS]
        lo = [100 * float(rows[(s, m)]["ci_low"]) for m in MODELS]
        hi = [100 * float(rows[(s, m)]["ci_high"]) for m in MODELS]
        c = 100 * float(ceil[s])
        ax.errorbar(xs, ca, yerr=[[a - b for a, b in zip(ca, lo)], [b - a for a, b in zip(ca, hi)]],
                    fmt="o", color="black", ms=4, capsize=2.5, lw=1, label=txt["point"])
        ax.axhline(c, ls="--", color="gray", lw=1, label=txt["ceil"])
        ax.set_title(f"{SCEN_LABEL.get(s, s)} (เพดาน {c:.2f})" if args.lang == "th" else f"{SCEN_LABEL.get(s, s)} (ceiling {c:.2f})",
                     fontsize=9)
        ax.set_xticks(xs)
        ax.set_xticklabels([SHORT[m] for m in MODELS])
        top = max(max(hi), c)
        bottom = min(lo)
        pad = (top - bottom) * 0.12 + 0.5
        ax.set_ylim(bottom - pad, top + pad)
        ax.grid(axis="y", color="0.9", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(txt["y"])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ["png", "pdf"]:
        path = os.path.join(args.result_dir, f"{args.out}.{ext}")
        fig.savefig(path, dpi=300)
        print(f"บันทึก {path}")


if __name__ == "__main__":
    main()
