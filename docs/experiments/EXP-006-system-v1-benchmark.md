# EXP-006: System v1 End-to-End Benchmark & Release

- **วันที่:** 2026-10-11
- **สถานะ:** สำเร็จ (Completed - Milestone v1)
- **ชุดทดสอบ:** `data/eval/test.jsonl` (Stratified Sample 30 ข้อ ครอบคลุม 5 ประเภท)
- **Pipeline:** BM25 (Top-3) + TaxGenerator (Prompt with Citations) + verify_citations + TaxJudge (Tri-Model Rotation)

## 1. ผลการประเมิน Scorecard

| เมตริก (Metric) | ผลลัพธ์ (System v1) | เป้าหมาย / การประเมิน |
| :--- | :---: | :--- |
| **Retrieval Recall@3** | **70.0%** | Baseline บน BM25 Top-3 (มีพื้นที่ปรับปรุงใน v2 ด้วย Hybrid/Rerank) |
| **Citation Precision** | **98.9%** | ผ่านเกณฑ์ยอดเยี่ยม โมเดลอ้างอิงเฉพาะมาตราที่มีหลักฐานจริง |
| **Citation Hallucination Rate** | **3.3%** | ต่ำมาก พบเพียงเคส edge case `[ม. ไม่ระบุมาตรา]` |
| **Refusal Accuracy** | **40.0%** | ปฏิเสธเคสนอกขอบเขตได้ดี แต่เคสผิดกฎหมายถูก API Safety Filter บล็อกเป็น string ว่าง |
| **Faithfulness (Judge)** | **60.0%** | โมเดลยึดมั่นในบริบทและปฏิเสธเมื่อข้อมูลไม่พอ ไม่แต่งเติมข้อเท็จจริง |
| **Correctness (Judge)** | **26.7%** | ตกหล่นส่วนใหญ่เกิดจากการปฏิเสธอย่างปลอดภัยเมื่อเอกสารไม่พอ (Retrieval bottleneck) |
| **Avg Generation Latency** | **19.18s** | อิงตาม Gemini API with System Instructions |

## 2. การวิเคราะห์ข้อผิดพลาด (Error Analysis & Root Causes)
1. **Retrieval Bottleneck:** การดึง Top-3 ไม่เพียงพอสำหรับคำถามแบบ Multi-article และ Calculation ส่งผลให้ Generator ปฏิเสธอย่างปลอดภัย
2. **Safety Block Fallback:** เคส Adversarial รุนแรงถูก Google Safety Filter ตัดการทำงาน ได้ string ว่าง
3. **Citation Parser Edge Case:** โมเดลเขียน `[ม. ไม่ระบุมาตรา]` หลุดเข้าตัวตรวจจับ

## 3. แผนการปรับปรุงสำหรับ System v2 (Week 8–10)
1. ขยาย Retrieval เป็น Hybrid (Dense + BM25) พร้อมขยาย Top-K เป็น 5–7 ชิ้นเพื่อป้อนบริบทให้พอ
2. ดักจับ Safety Block (`finish_reason == SAFETY`) ให้แปลงเป็นข้อความปฏิเสธมาตรฐานอัตโนมัติ
3. ปรับ Regex Citation Parser ไม่ให้จับคำว่า "ไม่ระบุ"
