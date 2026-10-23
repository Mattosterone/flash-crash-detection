# PREREG.md — กำหนดก่อนดูผล full run (commit ไฟล์นี้ก่อนส่ง job HPC)

1. Primary configuration ของตารางหลัก = A1 (adaptive ตามที่รันจริงใน submitted v1). A2 (ตาม paper เดิม) และ E4 รายงานเป็น sensitivity
2. Y* (target กลาง): drawdown ภายใน 60 bars ใช้ low ≤ −c·σ60 โดยคำนวณ c ∈ {2.0, 2.5, 3.0, 3.5, 4.0}; c หลัก = ค่า c ที่เล็กที่สุดที่ทำให้ Y* positive rate บน full data ของ EUR/USD ≤ 30% (เลือกจาก rate อย่างเดียว ก่อนดูผลโมเดล; ใช้ c เดียวกันกับ ETH/USD) — แก้ 23 ต.ค. เพราะ tiny run ได้ rate 60–69% ที่ c = 2.0 และ σ60 = ความผันผวนของผลตอบแทน 60 นาที = √60 × std ของ log return 1 bar ย้อนหลัง 5 วัน (แก้ 23 ต.ค.: โค้ดเดิมใช้ std 1 bar โดยไม่คูณ √60 ทำให้ threshold เล็กเกินไป). Robustness: Y*_bps = −15 bps
3. Metric หลักของ RQ1: MCC, normalized AP (nap) และ ROC-AUC บน Y* · metric รอง: pr_lift, BSS
4. Decision rule:
   - Scenario A: ΔMCC และ ΔROC-AUC(Y*) ของ A1 − A5 มี 95% CI ไม่คร่อม 0 และ A1 ชนะ A3 (placebo) ใน ≥ 70% ของ configs E4
   - Scenario B: ชนะ A5 แต่ไม่ชนะ A3 หรือชนะเฉพาะบาง config
   - Scenario C: นอกเหนือจากนี้
5. Bootstrap: block = 1 วัน, n = 1,000, seed = 42
6. GRU "ดีกว่า" ต้องมี CI ของ ΔPR-AUC ไม่คร่อม 0 (มิฉะนั้นเขียนว่าไม่ต่างอย่างมีนัยสำคัญ)
7. E10 (ETH/USD): ใช้พารามิเตอร์ทุกตัวเหมือน EUR/USD ไม่จูนใหม่. ถือว่า "generalize" เมื่อทิศทางของ ΔMCC และ ΔROC-AUC(Y*) ของ A1 − A5 ตรงกับ EUR/USD; ถ้าทิศทางต่างกันให้รายงานตรงๆ เป็นข้อจำกัด
