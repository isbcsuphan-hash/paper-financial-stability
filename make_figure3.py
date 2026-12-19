"""ภาพที่ 3: การทดลองควบคุม ความถูกต้องบนชุดทดสอบเมื่อสัดส่วนความแปรปรวนที่สังเกตไม่ได้ (ρ) เพิ่มขึ้น
(financial stability label study)

แกนนอนคือ ρ แกนตั้งคือ test CA จุดคือค่าเฉลี่ยจาก u 5 ชุด เส้นตั้งคือ ± SD (ρ = 0 มีชุดเดียว ไม่มี SD)
เส้นประสีเทาคือเพดานทางทฤษฎี (กฎของเบย์ ค่าที่ได้จริงบนชุดทดสอบ เฉลี่ย 5 ชุด)
ตัวเลขอ่านจาก controlled_experiment_summary.csv เท่านั้น

วิธีรัน (ที่โฟลเดอร์ แก้ไขรอบ1):
  & $py make_figure3.py "ผลรันใหม่"
  ตัวเลือก: --font "TH Sarabun New"  --lang en  --out figure3  --fullnames (ชื่อแบบจำลองเต็มในคำอธิบายเส้น)

ผลลัพธ์ในโฟลเดอร์ผลรันใหม่: figure3.png (300 dpi) และ figure3.pdf
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["Logistic Regression", "Random Forest", "Neural Network"]
LABEL = {"Random Forest": "RF", "Logistic Regression": "LR", "Neural Network": "NN"}
MARKER = {"Random Forest": "^", "Logistic Regression": "D", "Neural Network": "o"}
COLOR = {"Random Forest": "#d95f02", "Logistic Regression": "#7570b3", "Neural Network": "#333333"}
OFFSET = {"Logistic Regression": -0.006, "Random Forest": 0.0, "Neural Network": 0.006}  # เลื่อนจุดไม่ให้ทับกัน
TEXT = {"th": dict(x="สัดส่วนความแปรปรวนที่สังเกตไม่ได้ (ρ)", y="ความถูกต้องบนชุดทดสอบ (%)", ceil="เพดานทางทฤษฎี"),
        "en": dict(x="Share of unobserved variance (ρ)", y="Test accuracy (%)", ceil="Theoretical ceiling")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--font", default="Tahoma")
    ap.add_argument("--lang", choices=["th", "en"], default="th")
    ap.add_argument("--out", default="figure3")
    ap.add_argument("--fullnames", action="store_true", help="คำอธิบายเส้นใช้ชื่อแบบจำลองเต็ม")
    args = ap.parse_args()
    plt.rcParams["font.family"] = args.font
    plt.rcParams["font.size"] = 9
    txt = TEXT[args.lang]

    with open(os.path.join(args.result_dir, "controlled_experiment_summary.csv"), encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    rhos = sorted({float(r["rho"]) for r in rows})
    assert rhos == [0.0, 0.1, 0.25, 0.5], f"ค่า ρ ในไฟล์ไม่ตรงที่ตกลงไว้: {rhos}"

    def get(rho, model, key):
        return next(float(r[key]) for r in rows if float(r["rho"]) == rho and r["model"] == model)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ceil = [100 * get(p, MODELS[0], "mean_ceiling_realized") for p in rhos]
    ax.plot(rhos, ceil, ls="--", color="0.55", lw=1.4, marker="_", ms=10, label=txt["ceil"])
    for m in MODELS:
        x = [p + OFFSET[m] for p in rhos]
        y = [100 * get(p, m, "mean_test_ca") for p in rhos]
        e = [100 * get(p, m, "sd_test_ca") for p in rhos]
        ax.errorbar(x, y, yerr=e, color=COLOR[m], marker=MARKER[m], ms=5, lw=1.3, capsize=2.5, label=m if args.fullnames else LABEL[m])
    ax.set_xticks(rhos)
    ax.set_xticklabels([f"{p:g}" for p in rhos])
    ax.set_xlabel(txt["x"])
    ax.set_ylabel(txt["y"])
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        path = os.path.join(args.result_dir, f"{args.out}.{ext}")
        fig.savefig(path, dpi=300)
        print(f"บันทึก {path}")


if __name__ == "__main__":
    main()
