/*
 * check_web_app_v2.js — ตรวจหน้าเว็บสาธิตฉบับแก้ไข (web_app_v2.html) ทั้งขั้นตอนในเบราว์เซอร์จริง
 * ป้อนชุดทดสอบทีละแถวผ่านช่องกรอก 10 ช่อง -> กดปุ่มคำนวณ -> อ่านผลที่หน้าเว็บแสดง แล้วเทียบ
 *   (ก) ระดับและความน่าจะเป็นของแบบจำลอง เทียบ Neural Network S3′ จาก Orange (S3p_test_predictions_v2.csv)
 *   (ข) ระดับตามสมการที่ (1) เทียบป้ายกำกับจริงในไฟล์ และคะแนนเทียบ stability_score
 * เกณฑ์ (ประกาศล่วงหน้า): ระดับ (ก) ตรง Orange 100% และระดับ (ข) ตรงป้ายจริง 100% ไม่งั้นถือว่าไม่ผ่าน
 * ต้องมี Node.js และ playwright (Chromium)
 *   node check_web_app_v2.js web_app_v2.html ../ป้ายกำกับใหม่/finance_stability_test.csv ../ผลรันใหม่/predictions_v2/S3p_test_predictions_v2.csv web_app_v2_check
 * ผลลัพธ์: web_app_v2_check.txt (สรุป), web_app_v2_check.csv (รายแถว), web_app_v2_screenshot.png
 */
const fs = require("fs");
const path = require("path");
const { chromium } = require("playwright");
const [htmlPath, testPath, predPath, outPrefix] = process.argv.slice(2);

function readCsv(p) {
  const lines = fs.readFileSync(p, "utf8").replace(/^﻿/, "").split(/\r?\n/).filter(l => l.length);
  const head = lines[0].split(",");
  return lines.slice(1).map(l => { const c = l.split(","); const o = {}; head.forEach((h, i) => { o[h] = c[i]; }); return o; });
}
const test = readCsv(testPath);
const pred = Object.fromEntries(readCsv(predPath).map(r => [r.user_id, r]));
const FIELDS = ["monthly_income_usd", "monthly_expenses_usd", "savings_usd", "credit_score", "has_loan",
  "loan_type", "loan_amount_usd", "loan_term_months", "monthly_emi_usd", "loan_interest_rate_pct"];
const CLASSES = ["Moderate", "Stable", "Unstable"];
const inputs = test.map(r => Object.fromEntries(FIELDS.map(f => [f, r[f]])));

(async () => {
  const t0 = Date.now();
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1360, height: 1150 } });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e)));
  await page.goto("file://" + path.resolve(htmlPath));
  await page.waitForSelector("#code");

  const shown = await page.evaluate(({ inputs, FIELDS, CLASSES }) => {
    const $ = id => document.getElementById(id);
    const out = [];
    for (const inp of inputs) {
      $("btnClear").click();
      $("has_loan").value = inp.has_loan; $("has_loan").dispatchEvent(new Event("change", { bubbles: true }));
      for (const f of FIELDS) {
        if (f === "has_loan" || $(f).closest("[hidden]")) continue;
        $(f).value = inp[f];
        $(f).dispatchEvent(new Event("input", { bubbles: true }));
      }
      $("form").requestSubmit();
      const ok = !$("result").hidden;
      out.push({
        code: ok ? $("code").textContent : "",
        probs: ok ? CLASSES.map(c => $("p-" + c).textContent) : [],
        msg: $("msg").hidden ? "" : $("msg").textContent,
        disagree: ok && !$("agree").hidden, near: ok && !$("nearCut").hidden, outside: !$("rangeNote").hidden
      });
    }
    return out;
  }, { inputs, FIELDS, CLASSES });

  let n = test.length, nnAgree = 0, probAgree = 0, maxPP = 0, fAgree = 0, maxScore = 0, noResult = 0,
    nnActual = 0, disagree = 0, near = 0, outside = 0, missing = 0;
  const csv = ["user_id,actual,orange_nn,web_nn,match_orange,web_formula,match_actual,web_score,file_score,"
    + "web_moderate,web_stable,web_unstable,orange_moderate,orange_stable,orange_unstable,near_cut,outside_range,web_message"];
  shown.forEach((s, i) => {
    const r = test[i], o = pred[r.user_id];
    if (!o) { missing++; return; }
    const [nn, fl, sc] = s.code ? s.code.split(" | ") : ["", "", ""];
    const op = CLASSES.map(c => (Number(o[`Neural Network P(${c})`]) * 100).toFixed(2) + "%");
    if (!s.code) noResult++;
    if (nn === o["Neural Network"]) nnAgree++;
    if (nn === r.financial_stability) nnActual++;
    if (fl === r.financial_stability) fAgree++;
    if (s.probs.join() === op.join()) probAgree++;
    s.probs.forEach((p, k) => { maxPP = Math.max(maxPP, Math.abs(parseFloat(p) - parseFloat(op[k]))); });
    if (sc) maxScore = Math.max(maxScore, Math.abs(Number(sc) - Number(r.stability_score)));
    if (s.disagree) disagree++;
    if (s.near) near++;
    if (s.outside) outside++;
    csv.push([r.user_id, r.financial_stability, o["Neural Network"], nn, nn === o["Neural Network"], fl,
      fl === r.financial_stability, sc, r.stability_score, ...(s.probs.length ? s.probs : ["", "", ""]), ...op,
      s.near, s.outside, `"${s.msg}"`].join(","));
  });

  await page.click("#btnSample");
  await page.waitForTimeout(500);
  await page.screenshot({ path: outPrefix.replace(/_check$/, "") + "_screenshot.png", fullPage: true });
  const sample = await page.evaluate(() => ({
    code: document.getElementById("code").textContent,
    p: ["Moderate", "Stable", "Unstable"].map(c => document.getElementById("p-" + c).textContent),
    note: document.getElementById("sampleNote").textContent
  }));
  await browser.close();

  const f = x => x.toLocaleString("en-US"), pct = x => (100 * x).toFixed(2) + "%";
  const pass = nnAgree === n && fAgree === n && missing === 0 && noResult === 0 && !errors.length;
  const txt = [
    "ตรวจหน้าเว็บสาธิตฉบับแก้ไขทั้งขั้นตอนในเบราว์เซอร์ (check_web_app_v2.js)",
    "วันที่รัน: " + new Date().toISOString().slice(0, 16).replace("T", " ") + " UTC | Chromium (Playwright) | Node.js " + process.version,
    "ไฟล์หน้าเว็บ: " + path.basename(htmlPath) + " | ชุดทดสอบ: " + path.basename(testPath) + " | ผล Orange: " + path.basename(predPath),
    "วิธีตรวจ: ป้อนแต่ละแถวผ่านช่องกรอก 10 ช่อง กดปุ่มคำนวณ อ่านผลที่หน้าเว็บแสดง",
    "จำนวนแถวที่ตรวจ: " + f(n) + (missing ? ` (หาแถวในไฟล์ผล Orange ไม่พบ ${f(missing)})` : ""),
    `(ก) ระดับจากแบบจำลองตรงกับ Neural Network S3′ ใน Orange: ${f(nnAgree)} / ${f(n)} = ${pct(nnAgree / n)}`,
    `(ก) ความน่าจะเป็นที่แสดง (ร้อยละ 2 ทศนิยม) ตรงกับ Orange ทั้ง 3 ระดับ: ${f(probAgree)} / ${f(n)} = ${pct(probAgree / n)} | ผลต่างสูงสุด ${maxPP.toFixed(2)} จุดร้อยละ (ไฟล์ Orange บันทึก 5 ทศนิยม)`,
    `(ก) CA ของระดับที่หน้าเว็บแสดงเทียบค่าจริง: ${pct(nnActual / n)}`,
    `(ข) ระดับตามสมการที่ (1) ตรงกับป้ายกำกับจริง: ${f(fAgree)} / ${f(n)} = ${pct(fAgree / n)} | ผลต่างคะแนนสูงสุดเทียบ stability_score ${maxScore.toExponential(2)}`,
    `แถวที่แบบจำลองกับสมการให้ระดับต่างกัน (แสดงข้อความเตือน): ${f(disagree)}`,
    `แถวที่คะแนนใกล้จุดตัด (แสดงข้อความเตือน): ${f(near)} | แถวที่มีค่านอกช่วงข้อมูลฝึก: ${f(outside)}`,
    `แถวที่หน้าเว็บไม่แสดงผล: ${f(noResult)}`,
    `ตัวอย่างบนหน้าเว็บ (${sample.note.replace("ตอนนี้แสดงตัวอย่าง: ", "")}): ${sample.code} | Moderate ${sample.p[0]} | Stable ${sample.p[1]} | Unstable ${sample.p[2]}`,
    "ข้อผิดพลาดของสคริปต์ในหน้าเว็บ: " + (errors.length ? errors.join(" | ") : "ไม่มี"),
    "เกณฑ์ (ประกาศล่วงหน้า): (ก) ตรง Orange 100% และ (ข) ตรงป้ายจริง 100% → " + (pass ? "ผ่าน" : "ไม่ผ่าน"),
    `เวลาที่ใช้: ${Math.round((Date.now() - t0) / 1000)} วินาที`
  ].join("\n");
  fs.writeFileSync(outPrefix + ".txt", txt + "\n");
  fs.writeFileSync(outPrefix + ".csv", "﻿" + csv.join("\n") + "\n");
  console.log(txt);
  process.exit(pass ? 0 : 1);
})().catch(e => { console.error("ERR", e); process.exit(1); });
