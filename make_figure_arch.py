# -*- coding: utf-8 -*-
"""
รูปที่ 3: แผนภาพสถาปัตยกรรมเว็บแอปพลิเคชันสาธิต (ภาษาอังกฤษ ขนาดหนึ่งคอลัมน์)
ข้อความในกล่องอิงข้อกำหนดของเว็บแอป และไฟล์ build_web_app_v2.py / web_app_v2_template.html
  - หน้า HTML/JavaScript คงที่ ทำงานในเบราว์เซอร์ ไม่ส่ง/ไม่เก็บข้อมูล
  - ตัวแปรนำเข้า 10 ตัว (S3′ ไม่มีประชากรศาสตร์)
  - ตรวจช่วงค่าเทียบ min–max ชุดฝึก (เตือน ไม่บล็อก)
  - ทาง (a) Neural Network S3′ (พารามิเตอร์ส่งออกจาก Orange) → ความน่าจะเป็น 3 ระดับ
  - ทาง (b) สมการที่ (1) (P_D จาก DTI ชุดฝึกที่ฝังไว้) → คะแนนและระดับตามจุดตัด 43.54 / 56.44
  - แสดงผล + คำเตือน (สองทางไม่ตรงกัน, ใกล้จุดตัด < 2.0 คะแนน, ค่านอกช่วง)

วิธีใช้ (PowerShell ในโฟลเดอร์ แก้ไขรอบ1):
  & $py make_figure_arch.py $res
ได้ figure_arch.png (300 dpi) และ figure_arch.pdf ในโฟลเดอร์ที่ระบุ
ตัวเลือก: --font (ค่าเริ่มต้น Tahoma) --width (นิ้ว, ค่าเริ่มต้น 3.3 ≈ หนึ่งคอลัมน์)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def box(ax, x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.02",
                                linewidth=0.8, edgecolor="#333333", facecolor=fc))
    ax.text(x, y + h / 2 - 0.022, title, ha="center", va="top", fontsize=7.2, fontweight="bold")
    ax.text(x, y + h / 2 - 0.058, "\n".join(lines), ha="center", va="top", fontsize=6.2, linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333333", shrinkA=0, shrinkB=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", help="โฟลเดอร์ที่จะบันทึกรูป (เช่น ผลรันใหม่)")
    ap.add_argument("--font", default="Tahoma")
    ap.add_argument("--width", type=float, default=3.3)
    a = ap.parse_args()

    plt.rcParams["font.family"] = a.font
    fig = plt.figure(figsize=(a.width, a.width * 1.30))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    c_in, c_chk, c_model, c_out = "#E8F1FB", "#FFF4DC", "#EAF6EA", "#F3E9F7"

    box(ax, 0.5, 0.91, 0.86, 0.13, "1. Input form",
        ["10 financial inputs (no demographic variables)",
         "income, expenses, savings, credit score, loan details"], c_in)
    box(ax, 0.5, 0.735, 0.86, 0.12, "2. Input check",
        ["Range check against training-set min–max",
         "(warning only, input is not blocked)"], c_chk)

    box(ax, 0.265, 0.51, 0.43, 0.20, "3a. Neural Network",
        ["S3′ model exported", "from Orange", "→ probability of", "each level"], c_model)
    box(ax, 0.735, 0.51, 0.43, 0.20, "3b. Equation (1)",
        ["Stability score with", "$P_D$ from embedded", "training DTI → level", "(cut-offs 43.54 / 56.44)"], c_model)

    box(ax, 0.5, 0.195, 0.86, 0.23, "4. Result display",
        ["Predicted level and class probabilities",
         "Equation (1) score on the cut-off bar",
         "Warnings: the two outputs disagree;",
         "score within 2.0 points of a cut-off;",
         "input outside the training range"], c_out)

    arrow(ax, 0.5, 0.845, 0.5, 0.795)
    arrow(ax, 0.40, 0.675, 0.265, 0.61)
    arrow(ax, 0.60, 0.675, 0.735, 0.61)
    arrow(ax, 0.265, 0.41, 0.40, 0.31)
    arrow(ax, 0.735, 0.41, 0.60, 0.31)

    ax.text(0.5, 0.025, "Static HTML/JavaScript page; runs in the browser and stores no data",
            ha="center", va="bottom", fontsize=5.8, style="italic", color="#444444")

    os.makedirs(a.out_dir, exist_ok=True)
    png = os.path.join(a.out_dir, "figure_arch.png")
    pdf = os.path.join(a.out_dir, "figure_arch.pdf")
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    print("saved", png)
    print("saved", pdf)


if __name__ == "__main__":
    main()
