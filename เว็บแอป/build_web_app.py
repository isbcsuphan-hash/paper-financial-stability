"""สร้างหน้าเว็บสาธิตฉบับแก้ไข (web_app_v2.html) จากแบบจำลอง S3′ (financial stability label study)

สิ่งที่สคริปต์ทำ (ไม่ฝึกแบบจำลองใหม่ ไม่ใช้ชุดทดสอบเลือกค่าใด ๆ):
  1. อ่าน Neural Network S3′ ที่ evaluate_orange.py บันทึกไว้ แล้วส่งออกพารามิเตอร์ด้วยวิธีเดียวกับ export_model_js.py
  2. อ่านพารามิเตอร์สมการที่ (1) จาก label_parameters.json และการแจกแจง DTI ของชุดฝึก (สำหรับ P_D)
  3. ช่วงค่าที่กรอก (ใช้เตือน ไม่บล็อก) = min–max ของชุดฝึก
  4. ตัวเลขในส่วนท้ายหน้าเว็บอ่านจาก test_metrics_v2.csv และ calibration_results.csv
  5. ตรวจในตัว: คะแนนตามสมการที่ (1) ที่คำนวณใหม่จากตัวเลขดิบของชุดฝึกต้องให้ป้ายกำกับตรงไฟล์ 100% ไม่งั้นหยุด
ตัวอย่างบนหน้าเว็บ = แถวที่ 400 ของชุดทดสอบใหม่ (ตัวอย่างในรูปที่ 3 ฉบับเดิมอยู่ในชุดฝึกของการแบ่งใหม่ จึงใช้ไม่ได้)

วิธีรัน (ที่โฟลเดอร์ แก้ไขรอบ1):
  & $py "เว็บแอป_v2\\build_web_app_v2.py"
ผลลัพธ์ในโฟลเดอร์ เว็บแอป_v2: web_app_v2.html, model_params_s3p.json, build_log.txt
"""
import csv
import datetime
import hashlib
import json
import math
import os
import pickle
import platform
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # โฟลเดอร์ แก้ไขรอบ1
MODEL = os.path.join(ROOT, "ผลรันใหม่", "models_v2", "S3p_model_v2_Neural_Network.pkcls")
LABEL_PARAMS = os.path.join(ROOT, "ป้ายกำกับใหม่", "label_parameters.json")
TRAIN = os.path.join(ROOT, "ป้ายกำกับใหม่", "finance_stability_train.csv")
TEST = os.path.join(ROOT, "ป้ายกำกับใหม่", "finance_stability_test.csv")
METRICS = os.path.join(ROOT, "ผลรันใหม่", "test_metrics_v2.csv")
CALIB = os.path.join(ROOT, "ผลรันใหม่", "calibration_results.csv")
TEMPLATE = os.path.join(HERE, "web_app_v2_template.html")
WEIGHTS = {"S": 30, "V": 25, "C": 25, "D": 20}
NEAR_CUT = 2.0  # เตือนเมื่อคะแนนห่างจุดตัดน้อยกว่าค่านี้ (ค่าที่ทีมกำหนดเพื่อการแสดงผล)
INPUTS = ["monthly_income_usd", "monthly_expenses_usd", "savings_usd", "has_loan", "loan_type", "loan_amount_usd",
          "loan_term_months", "monthly_emi_usd", "loan_interest_rate_pct", "credit_score"]
NUMERIC = [c for c in INPUTS if c not in ("has_loan", "loan_type")]
SAMPLE_ROW = 400
log = []


def say(s=""):
    print(s)
    log.append(s)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_nn(model_path):
    """วิธีเดียวกับ Orange Mining/results/export_model_js.py"""
    model = pickle.load(open(model_path, "rb"))
    skl = model.skl_model
    assert skl.activation == "relu" and skl.out_activation_ == "softmax", (skl.activation, skl.out_activation_)

    def chain(var):
        steps = []
        while var.compute_value is not None:
            cv = var.compute_value
            name = type(cv).__name__
            if name == "Normalizer":
                steps.append({"type": "normalize", "offset": float(cv.offset), "factor": float(cv.factor)})
            elif name == "ReplaceUnknowns":
                steps.append({"type": "impute", "value": float(cv.value)})
            elif name == "Indicator":
                steps.append({"type": "indicator", "index": int(cv.value)})
            else:
                raise SystemExit(f"ไม่รู้จักขั้นตอน {name} ของ {var.name}")
            var = cv.variable
        return var, steps[::-1]

    orig = {v.name: v for v in model.original_domain.attributes}
    assert sorted(orig) == sorted(INPUTS), f"ตัวแปรนำเข้าของแบบจำลองไม่ใช่ S3′: {sorted(orig)}"
    features = []
    for a in model.domain.attributes:
        src, steps = chain(a)
        f = {"name": a.name, "source": src.name, "steps": steps}
        if steps and steps[0]["type"] == "indicator":
            f["category"] = orig[src.name].values[steps[0]["index"]]
        features.append(f)
    return {
        "source_model": os.path.basename(model_path),
        "class_values": list(model.domain.class_var.values),
        "class_index_of_output": [int(c) for c in skl.classes_],
        "features": features,
        "layers": [{"W": W.tolist(), "b": b.tolist()} for W, b in zip(skl.coefs_, skl.intercepts_)],
        "hidden_activation": skl.activation,
        "output_activation": skl.out_activation_,
    }, [len(skl.coefs_[0])] + [len(b) for b in skl.intercepts_]


def js_round2(x):
    """ปัด 2 ทศนิยมแบบเดียวกับ Math.round(x * 100) / 100 ใน JavaScript"""
    return math.floor(x * 100 + 0.5) / 100


def read_csv(path):
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main():
    say(f"สร้างหน้าเว็บสาธิตฉบับแก้ไข | วันที่รัน {datetime.datetime.now():%Y-%m-%d %H:%M}")
    say(f"Python {platform.python_version()} | {platform.platform()}")
    params, shape = export_nn(MODEL)
    say(f"แบบจำลอง: {os.path.basename(MODEL)} SHA-256 {sha256(MODEL)} | คอลัมน์ {shape[0]} → ชั้นซ่อน {shape[1:-1]} → {shape[-1]} ระดับ")

    lp = json.load(open(LABEL_PARAMS, encoding="utf-8"))
    mm = lp["min_max_from_train"]
    train = read_csv(TRAIN)
    assert len(train) == lp["n_train"], (len(train), lp["n_train"])
    dti = np.array([float(r["debt_to_income_ratio"]) for r in train])
    values, counts = np.unique(dti, return_counts=True)
    cum_less = np.concatenate([[0], np.cumsum(counts)[:-1]])
    formula = {
        "weights": WEIGHTS,
        "min_max": {k: [v["min"], v["max"]] for k, v in mm.items()},
        "dti_values": values.tolist(), "dti_counts": counts.tolist(), "dti_cum_less": cum_less.tolist(),
        "n_train": len(train), "q1": lp["tertile_cuts_from_train"]["q1"], "q2": lp["tertile_cuts_from_train"]["q2"],
        "near_cut": NEAR_CUT,
    }

    # ตรวจในตัว: คำนวณคะแนนจากตัวเลขดิบของชุดฝึก ต้องได้ป้ายกำกับตรงไฟล์ (ทำแบบเดียวกับ JavaScript ในหน้าเว็บ)
    def score(r):
        inc = float(r["monthly_income_usd"])
        s = (inc - float(r["monthly_expenses_usd"])) / inc
        v = js_round2(float(r["savings_usd"]) / (inc * 12))
        d = js_round2(float(r["monthly_emi_usd"]) / inc)
        if (v, d) != (float(r["savings_to_income_ratio"]), float(r["debt_to_income_ratio"])):
            ratio_mismatch.append(r["user_id"])
        nm = lambda x, k: min(1.0, max(0.0, (x - mm[k]["min"]) / (mm[k]["max"] - mm[k]["min"])))
        i = int(np.searchsorted(values, d, side="left"))
        eq = int(counts[i]) if i < len(values) and values[i] == d else 0
        pd_ = ((int(cum_less[i]) if i < len(values) else len(train)) + 0.5 * eq) / len(train)
        sc = (WEIGHTS["S"] * nm(s, "surplus_ratio") + WEIGHTS["V"] * nm(v, "savings_to_income_ratio")
              + WEIGHTS["C"] * nm(float(r["credit_score"]), "credit_score") + WEIGHTS["D"] * (1 - pd_))
        return sc, ("Unstable" if sc <= formula["q1"] else "Moderate" if sc <= formula["q2"] else "Stable")

    ratio_mismatch = []
    res = [score(r) for r in train]
    say(f"อัตราส่วนเงินออม/DTI ที่ปัดใหม่ไม่ตรงคอลัมน์ในไฟล์: {len(ratio_mismatch)} แถว")
    match = sum(lab == r["financial_stability"] for (_, lab), r in zip(res, train))
    maxdiff = max(abs(sc - float(r["stability_score"])) for (sc, _), r in zip(res, train))
    say(f"ตรวจสมการที่ (1) จากตัวเลขดิบชุดฝึก: ป้ายตรง {match:,}/{len(train):,} | ผลต่างคะแนนสูงสุด {maxdiff:.2e}")
    if match != len(train):
        say("!! ป้ายกำกับไม่ตรง 100% หยุด")
        open(os.path.join(HERE, "build_log.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
        sys.exit(1)
    scores = [sc for sc, _ in res]
    formula["score_range"] = [float(np.floor(min(scores))), float(np.ceil(max(scores)))]

    input_range = {}
    for c in NUMERIC:
        loan_field = c in ("loan_amount_usd", "loan_term_months", "monthly_emi_usd", "loan_interest_rate_pct")
        x = [float(r[c]) for r in train if not (loan_field and r["has_loan"] == "No")]
        input_range[c] = [round(min(x), 2), round(max(x), 2)]
    say("ช่วงค่าที่กรอก (min–max ชุดฝึก ใช้เตือน ไม่บล็อก; ค่าสินเชื่อนับเฉพาะผู้มีสินเชื่อ): "
        + "; ".join(f"{k} {v[0]:g}–{v[1]:g}" for k, v in input_range.items()))

    test = read_csv(TEST)
    sr = test[SAMPLE_ROW - 1]
    sample = {c: (sr[c] if c in ("has_loan", "loan_type") else float(sr[c])) for c in INPUTS}
    if sample["has_loan"] == "No":
        sample.pop("loan_type")
    say(f"ตัวอย่าง: แถวที่ {SAMPLE_ROW} ของชุดทดสอบ {sr['user_id']} ค่าจริง {sr['financial_stability']}")

    met = next(r for r in read_csv(METRICS) if r["scenario"] == "S3p" and r["model"] == "Neural Network")
    cal = next(r for r in read_csv(CALIB) if r["scenario"] == "S3p" and r["model"] == "Neural Network")
    test_ca, brier, ece = 100 * float(met["test_ca"]), float(met["brier"]), float(cal["max_class_ece"])
    assert ece <= 0.02, "ECE เกินเกณฑ์ ต้องเปลี่ยนการแสดงผลเป็นระดับ + มั่นใจสูง/ต่ำ ตามที่ตกลงไว้"
    say(f"ตัวเลขส่วนท้าย: test CA {test_ca:.2f}% | Brier {brier:.3f} | ECE แยกระดับสูงสุด {ece:.4f}")

    params.update({"formula": formula, "input_range": input_range, "sample": sample})
    pj = os.path.join(HERE, "model_params_s3p.json")
    json.dump(params, open(pj, "w", encoding="utf-8"), ensure_ascii=False)
    html = open(TEMPLATE, encoding="utf-8").read()
    rep = {"__PARAMS__": json.dumps(params, ensure_ascii=False).replace("</", "<\\/"),
           "__SAMPLE_NOTE__": f"แถวที่ {SAMPLE_ROW} ของชุดทดสอบ ({sr['user_id']} ค่าจริง {sr['financial_stability']})",
           "__TEST_CA__": f"{test_ca:.2f}", "__BRIER__": f"{brier:.3f}", "__ECE__": f"{ece:.3f}",
           "__SOURCE__": f"{os.path.basename(MODEL)}, label_parameters.json, การแจกแจง DTI ของชุดฝึก (build_web_app_v2.py)"}
    for k, v in rep.items():
        assert k in html, k
        html = html.replace(k, v)
    out = os.path.join(HERE, "web_app_v2.html")
    open(out, "w", encoding="utf-8").write(html)
    say(f"บันทึก {os.path.basename(out)} SHA-256 {sha256(out)} และ {os.path.basename(pj)}")
    open(os.path.join(HERE, "build_log.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
