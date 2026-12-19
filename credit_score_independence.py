"""ตรวจว่า credit_score เป็นอิสระจากตัวแปรอื่น ใช้ข้อมูลดิบ ไม่ใช้ป้ายกำกับ
วิธีรัน (PowerShell ที่โฟลเดอร์ แก้ไขรอบ1):
  & $py credit_score_independence.py "..\\Orange Mining\\synthetic_personal_finance_dataset.csv"
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import KFold, cross_val_score

d = pd.read_csv(sys.argv[1], keep_default_na=False)
y = d["credit_score"].astype(float)
X = d.drop(columns=["user_id", "record_date", "credit_score"]).copy()
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].astype("category").cat.codes
X = X.astype(float)
X["surplus_ratio"] = (d.monthly_income_usd - d.monthly_expenses_usd) / d.monthly_income_usd
kf = KFold(5, shuffle=True, random_state=0)
for name, m in [("HistGradientBoosting", HistGradientBoostingRegressor(random_state=0)),
                ("RandomForest", RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=0))]:
    r2 = cross_val_score(m, X, y, cv=kf, scoring="r2")
    print(f"{name} R2 (5-fold): {np.round(r2, 4)}  min={r2.min():.3f} max={r2.max():.3f}")
mi = mutual_info_regression(X, y, random_state=0)
mis = mutual_info_regression(X, np.random.default_rng(0).permutation(y), random_state=0)
print("MI สูงสุด:", round(float(mi.max()), 4), "ตัวแปร", X.columns[int(mi.argmax())])
print("MI สูงสุดเมื่อสลับ credit_score แบบสุ่ม:", round(float(mis.max()), 4))
print("r สูงสุด:", round(float(X.corrwith(y).abs().max()), 4))
p = 0.6818
print("SE ของ CA ชุดทดสอบ (n=6484, p=0.6818):", round(100 * np.sqrt(p * (1 - p) / 6484), 2), "จุด")
print("r(รายได้,รายจ่าย) =", round(d.monthly_income_usd.corr(d.monthly_expenses_usd), 3),
      " r(รายได้,เงินออม) =", round(d.monthly_income_usd.corr(d.savings_usd), 3))