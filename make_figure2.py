"""ภาพที่ 2: ความถูกต้องบนชุดทดสอบของแต่ละแบบจำลองข้ามสถานการณ์ (financial stability label study)

เส้นทึบเชื่อมสถานการณ์ที่ตัดตัวแปรต่อเนื่องกัน S1 → S2 → S3 → S4 → S5
S3′ (S3 ตัดตัวแปรประชากรศาสตร์) เป็นทางแยกจาก S3 วาดด้วยเส้นประจาก S3 ไปยัง S3′
เส้นประสีเทาคือเพดานทางทฤษฎี ตัวเลขอ่านจาก test_metrics_v2.csv และ ceilings_v2.json เท่านั้น

วิธีรัน (ที่โฟลเดอร์ แก้ไขรอบ1):
  & $py make_figure2.py "ผลรันใหม่"
  ตัวเลือก: --font "TH Sarabun New"  --lang en  --out figure2  --ci (แสดงแถบ CI 95%)  --fullnames (ชื่อแบบจำลองเต็มในคำอธิบายเส้น)

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่: figure2.png (300 dpi) และ figure2.pdf
"""
import argparse
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["Tree", "Random Forest", "Logistic Regression", "kNN", "Neural Network"]
LABEL = {"Tree": "DT", "Random Forest": "RF", "Logistic Regression": "LR", "kNN": "kNN", "Neural Network": "NN"}
FULL = {"Tree": "Decision Tree", "Random Forest": "Random Forest", "Logistic Regression": "Logistic Regression",
        "kNN": "kNN", "Neural Network": "Neural Network"}
MARKER = {"Tree": "s", "Random Forest": "^", "Logistic Regression": "D", "kNN": "v", "Neural Network": "o"}
COLOR = {"Tree": "#1b9e77", "Random Forest": "#d95f02", "Logistic Regression": "#7570b3",
         "kNN": "#e7298a", "Neural Network": "#333333"}
MAIN = ["S1", "S2", "S3", "S4", "S5"]
XPOS = {"S1": 0, "S2": 1, "S3": 2, "S3p": 2.5, "S4": 3.5, "S5": 4.5}
XLAB = {"S1": "S1", "S2": "S2", "S3": "S3", "S3p": "S3′", "S4": "S4", "S5": "S5"}
TEXT = {"th": dict(y="ความถูกต้องบนชุดทดสอบ (%)", x="สถานการณ์", ceil="เพดานทางทฤษฎี"),
        "en": dict(y="Test accuracy (%)", x="Scenario", ceil="Theoretical ceiling")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--font", default="Tahoma")
    ap.add_argument("--lang", choices=["th", "en"], default="th")
    ap.add_argument("--out", default="figure2")
    ap.add_argument("--ci", action="store_true", help="แสดงแถบ CI 95% แบบ Wilson")
    ap.add_argument("--fullnames", action="store_true", help="คำอธิบายเส้นใช้ชื่อแบบจำลองเต็ม (ไม่ต้องนิยามตัวย่อในคำบรรยายรูป)")
    args = ap.parse_args()
    plt.rcParams["font.family"] = args.font
    plt.rcParams["font.size"] = 9
    txt = TEXT[args.lang]

    rows = {}
    with open(os.path.join(args.result_dir, "test_metrics_v2.csv"), encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            rows[(r["scenario"], r["model"])] = r
    ceil = json.load(open(os.path.join(args.result_dir, "ceilings_v2.json"), encoding="utf-8"))
    missing = [(s, m) for s in XPOS for m in MODELS if (s, m) not in rows]
    assert not missing, f"test_metrics_v2.csv ไม่ครบ: {missing}"

    def ca(s, m, k="test_ca"):
        return 100 * float(rows[(s, m)][k])

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    # เพดาน: เส้นประสีเทาแนวนอนสั้นที่แต่ละสถานการณ์
    for i, s in enumerate(XPOS):
        c = 100 * float(ceil[s])
        ax.plot([XPOS[s] - 0.22, XPOS[s] + 0.22], [c, c], ls="--", color="0.55", lw=1.2,
                label=txt["ceil"] if i == 0 else None)
    for m in MODELS:
        kw = dict(color=COLOR[m], marker=MARKER[m], ms=5)
        ax.plot([XPOS[s] for s in MAIN], [ca(s, m) for s in MAIN], lw=1.3, label=(FULL if args.fullnames else LABEL)[m], **kw)
        ax.plot([XPOS["S3"], XPOS["S3p"]], [ca("S3", m), ca("S3p", m)], lw=1.1, ls=":", **kw)
        if args.ci:
            for s in XPOS:
                ax.plot([XPOS[s]] * 2, [ca(s, m, "ci_low"), ca(s, m, "ci_high")], color=COLOR[m], lw=0.8)
    ax.set_xticks(list(XPOS.values()))
    ax.set_xticklabels([XLAB[s] for s in XPOS])
    ax.set_xlabel(txt["x"])
    ax.set_ylabel(txt["y"])
    ax.set_ylim(25, 102)
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(args.result_dir, f"{args.out}.{ext}")
        fig.savefig(path, dpi=300)
        print(f"บันทึก {path}")


if __name__ == "__main__":
    main()
