"""สร้างตัวแปรเป้าหมาย financial_stability ใหม่จากสมการที่ (1) (financial stability label study)

ขั้นตอน
  1. อ่านไฟล์ดิบจาก Kaggle (synthetic_personal_finance_dataset.csv, 20 คอลัมน์)
  2. เติม loan_type ที่ว่างเป็น "None" (เฉพาะแถวที่ has_loan = No) และสร้าง surplus_ratio
  3. แบ่งข้อมูลแบบสุ่มด้วยค่าสุ่มคงที่เป็นชุดฝึก 80% และชุดทดสอบ 20% ก่อนสร้างตัวแปรเป้าหมาย
  4. คำนวณพารามิเตอร์ของดัชนีจากชุดฝึกเท่านั้น ได้แก่ ค่าต่ำสุด–สูงสุดของ S, V, C
     การแจกแจงของ debt_to_income_ratio และจุดตัดเทอร์ไทล์ แล้วใช้ค่าเดียวกันกับชุดทดสอบ
  5. stability_score = 30·S′ + 25·V′ + 25·C′ + 20·(1 − P_D)
       S′, V′, C′ = surplus_ratio, savings_to_income_ratio, credit_score ปรับเป็น 0–1 ด้วยค่าต่ำสุด–สูงสุดของชุดฝึก
                    (ค่าในชุดทดสอบที่อยู่นอกช่วงถูกตัดให้อยู่ใน 0–1)
       P_D        = อันดับเปอร์เซ็นไทล์ของ debt_to_income_ratio เทียบกับชุดฝึก
                    = (จำนวนค่าในชุดฝึกที่น้อยกว่า + 0.5 × จำนวนค่าที่เท่ากัน) ÷ จำนวนชุดฝึก
     คะแนนไม่ปัดเศษ เพื่อไม่ให้เกิดค่าซ้ำที่จุดตัด
  6. ระดับ: Unstable ถ้าคะแนน ≤ เทอร์ไทล์ที่ 1, Moderate ถ้า ≤ เทอร์ไทล์ที่ 2, นอกนั้น Stable

วิธีรัน
  python make_labels.py <synthetic_personal_finance_dataset.csv> <โฟลเดอร์ผลลัพธ์> [ไฟล์ป้ายกำกับเดิม.csv] [--seed 2026]

ผลลัพธ์
  finance_stability_train.csv / finance_stability_test.csv   ไฟล์สำหรับ Orange (คอลัมน์ชื่อเดิมทุกตัว)
  label_parameters.json                                       พารามิเตอร์ทั้งหมดที่ใช้สร้างป้ายกำกับ
  make_labels_log.txt                                         จำนวนต่อระดับ ค่า SHA-256 และการเทียบกับป้ายเดิม
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

args = [a for a in sys.argv[1:] if not a.startswith("--")]
seed = 2026
if "--seed" in sys.argv:
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    args = [a for a in args if a != str(seed)]
raw_csv, out_dir = args[0], args[1]
old_csv = args[2] if len(args) > 2 else None
os.makedirs(out_dir, exist_ok=True)
WEIGHTS = {"S": 30, "V": 25, "C": 25, "D": 20}
TEST_SHARE = 0.20


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- 1–2 อ่านและเตรียมข้อมูล ----------
# keep_default_na=False: ไฟล์ดิบเขียน loan_type ของผู้ไม่มีสินเชื่อเป็นข้อความ "None" อยู่แล้ว
# ถ้าใช้ค่าเริ่มต้นของ pandas คำว่า "None" จะถูกอ่านเป็นค่าว่าง (ไฟล์ดิบไม่มีช่องว่างจริงเลย)
df = pd.read_csv(raw_csv, keep_default_na=False)
assert df.shape == (32424, 20), f"ขนาดไฟล์ดิบไม่ตรงที่คาด: {df.shape}"
assert "stability_score" not in df.columns
assert ((df["loan_type"] == "None") == (df["has_loan"] == "No")).all(), "loan_type = None ไม่ตรงกับ has_loan = No"
assert not (df == "").any().any(), "พบช่องว่างในไฟล์ดิบ"
df["surplus_ratio"] = (df["monthly_income_usd"] - df["monthly_expenses_usd"]) / df["monthly_income_usd"]

# ---------- 3 แบ่งข้อมูลก่อนสร้างเป้าหมาย ----------
n = len(df)
n_test = int(n * TEST_SHARE)
perm = np.random.RandomState(seed).permutation(n)
is_test = np.zeros(n, dtype=bool)
is_test[perm[:n_test]] = True
train = df.loc[~is_test]

# ---------- 4 พารามิเตอร์จากชุดฝึก ----------
cols = {"S": "surplus_ratio", "V": "savings_to_income_ratio", "C": "credit_score"}
rng = {k: (float(train[c].min()), float(train[c].max())) for k, c in cols.items()}
dti_sorted = np.sort(train["debt_to_income_ratio"].to_numpy(dtype=float))


def percentile_rank(x):
    x = np.asarray(x, dtype=float)
    less = np.searchsorted(dti_sorted, x, side="left")
    equal = np.searchsorted(dti_sorted, x, side="right") - less
    return (less + 0.5 * equal) / len(dti_sorted)


def score(frame):
    s = {k: ((frame[cols[k]].astype(float) - rng[k][0]) / (rng[k][1] - rng[k][0])).clip(0, 1) for k in cols}
    pd_ = percentile_rank(frame["debt_to_income_ratio"])
    return WEIGHTS["S"] * s["S"] + WEIGHTS["V"] * s["V"] + WEIGHTS["C"] * s["C"] + WEIGHTS["D"] * (1 - pd_)


df["stability_score"] = score(df)
q1 = float(df.loc[~is_test, "stability_score"].quantile(1 / 3))
q2 = float(df.loc[~is_test, "stability_score"].quantile(2 / 3))
df["financial_stability"] = np.where(df["stability_score"] <= q1, "Unstable",
                                     np.where(df["stability_score"] <= q2, "Moderate", "Stable"))

# ---------- 5 บันทึกไฟล์ ----------
order = list(pd.read_csv(raw_csv, nrows=0).columns) + ["surplus_ratio", "stability_score", "financial_stability"]
paths = {"train": os.path.join(out_dir, "finance_stability_train.csv"),
         "test": os.path.join(out_dir, "finance_stability_test.csv")}
df.loc[~is_test, order].to_csv(paths["train"], index=False, float_format="%.6f")
df.loc[is_test, order].to_csv(paths["test"], index=False, float_format="%.6f")

params = {
    "formula": "stability_score = 30*S' + 25*V' + 25*C' + 20*(1 - P_D)",
    "seed": seed, "n_total": n, "n_train": int((~is_test).sum()), "n_test": int(is_test.sum()),
    "min_max_from_train": {cols[k]: {"min": v[0], "max": v[1]} for k, v in rng.items()},
    "P_D": "(train values < x + 0.5 * train values == x) / n_train, debt_to_income_ratio as given in the dataset",
    "tertile_cuts_from_train": {"q1": q1, "q2": q2},
    "class_rule": "Unstable if score <= q1; Moderate if score <= q2; else Stable",
}
with open(os.path.join(out_dir, "label_parameters.json"), "w", encoding="utf-8") as fh:
    json.dump(params, fh, ensure_ascii=False, indent=2)

# ---------- 6 บันทึกผลตรวจ ----------
lines = [f"ค่าสุ่ม (seed) = {seed}",
         f"ชุดฝึก {params['n_train']:,} รายการ ชุดทดสอบ {params['n_test']:,} รายการ",
         f"จุดตัดเทอร์ไทล์จากชุดฝึก: {q1:.4f} และ {q2:.4f}",
         f"ช่วงคะแนน: {df['stability_score'].min():.2f}–{df['stability_score'].max():.2f}",
         f"ค่าคะแนนซ้ำที่จุดตัด: {(df['stability_score'] == q1).sum()} และ {(df['stability_score'] == q2).sum()}"]
for name, mask in [("ชุดฝึก", ~is_test), ("ชุดทดสอบ", is_test)]:
    counts = df.loc[mask, "financial_stability"].value_counts().reindex(["Unstable", "Moderate", "Stable"])
    lines.append(f"{name}: " + ", ".join(f"{k} {v:,}" for k, v in counts.items()))
check = df.loc[~is_test]
recon = score(check)
lines.append(f"ตรวจซ้ำ: คะแนนชุดฝึกที่คำนวณใหม่ต่างจากไฟล์ไม่เกิน {float((recon - check['stability_score']).abs().max()):.2e}")
if old_csv:
    old = pd.read_csv(old_csv, keep_default_na=False)[["user_id", "financial_stability"]]
    m = df[["user_id", "financial_stability"]].merge(old, on="user_id", suffixes=("_new", "_old"))
    agree = (m.financial_stability_new == m.financial_stability_old).mean()
    lines.append(f"ป้ายกำกับใหม่ตรงกับป้ายเดิม (ฉบับส่งครั้งแรก): {100 * agree:.2f}% ของ {len(m):,} รายการ")
    lines.append("ตารางไขว้ ป้ายเดิม (แถว) × ป้ายใหม่ (คอลัมน์):")
    lines.append(pd.crosstab(m.financial_stability_old, m.financial_stability_new).to_string())
lines.append("SHA-256")
lines.append(f"  ไฟล์ดิบ {os.path.basename(raw_csv)}: {sha256(raw_csv)}")
for k, p in paths.items():
    lines.append(f"  {os.path.basename(p)}: {sha256(p)}")
with open(os.path.join(out_dir, "make_labels_log.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
