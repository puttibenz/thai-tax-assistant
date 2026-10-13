# DEC-005: การเลือกสถาปัตยกรรมโมเดลและกลยุทธ์การประมวลผลสำหรับ ThaiTax Agent

- **สถานะ:** Accepted
- **วันที่:** 2026-10-14
- **ผู้มีส่วนร่วม:** ผู้พัฒนา

---

## 1. บริบท (Context)

ในสัปดาห์ที่ 10 ของโปรเจกต์ ได้ดำเนินการทดสอบเปรียบเทียบระบบ 3 รูปแบบ (Three-System Benchmark) บนชุดทดสอบมาตรฐานปีภาษี 2568 (`data/eval/test.jsonl` จำนวน 83 ข้อ) ตามรายงานการทดลอง **EXP-009** ได้แก่:
1. **System A:** Zero-shot Base Model (Prompt Only)
2. **System B:** RAG + Base Model (`Qwen/Qwen2.5-3B-Instruct` 4-bit)
3. **System C:** RAG + Fine-tuned Model (`Qwen/Qwen2.5-3B-Instruct` + QLoRA Adapter)

ระบบกำลังจะก้าวเข้าสู่ **Phase 4: Agent (สัปดาห์ที่ 11–12)** ซึ่งต้องมีโมเดลสมองหลักสำหรับขับเคลื่อน Agent Loop, การเรียกใช้เครื่องมือ (Tool Calling), และการสรุปคำตอบกฎหมายภาษีที่ตรวจสอบได้

---

## 2. ทางเลือกที่พิจารณา (Options Considered)

### 2.1 สถาปัตยกรรมโมเดลหลัก (Core Model Architecture)
1. **Base Model (`Qwen2.5-3B-Instruct`) + Prompt Engineering:**
   - *ข้อดี:* เรียบง่าย ไม่ต้องจัดการ Adapter หรือกังวลเรื่องการ merge น้ำหนัก
   - *ข้อเสีย:* อ้างอิงมาตราผิดบ่อย (Citation Precision 65.9%, Hallucination 14 ครั้ง) และเกิดอาการ Over-refuse ในคำถาม Direct Lookup สูงถึง 47.8% รวมถึงมีอาการพูดขัดแย้งในตัวเอง
2. **Fine-tuned QLoRA Model (ตัวเลือกที่เลือก):**
   - *ข้อดี:* Citation Precision สมบูรณ์แบบ 100% (40/40 ครั้ง), **Zero Citation Hallucination (0 ครั้ง)**, ตอบกระชับ ปฏิเสธตามมาตรฐาน ไม่พูดวนลูป และ Latency ไวที่สุด (18.19 วินาที)
   - *ข้อเสีย:* ต้องบริหารจัดการน้ำหนัก Adapter เพิ่มเติม
3. **Dual-Model Hybrid:**
   - ใช้ Base Model ทำ Routing/Tool Calling และใช้ Fine-tuned Model สรุปคำตอบ
   - *ข้อเสีย:* สิ้นเปลืองทรัพยากร VRAM และเพิ่มความหน่วง (Latency) เกินความจำเป็นบน RTX 3060 12GB

### 2.2 การจัดการคอขวดด้านคณิตศาสตร์ (Arithmetic Calculation Bottleneck)
1. **พึ่งพา LLM ในการคำนวณภาษีโดยตรง:**
   - *ข้อเสีย:* โมเดล 3B ล้มเหลวในการคำนวณภาษีขั้นบันไดแบบอัตราก้าวหน้าหลายขั้นตอน (พบในเคส `test-010`) แม้จะรู้ว่าต้องใช้มาตราใด
2. **สร้าง Deterministic Python Tool (`calculate_tax`) (ตัวเลือกที่เลือก):**
   - ให้ LLM สกัดเฉพาะตัวแปร (รายได้, สถานะ, จำนวนผู้ลดหย่อน) ส่งให้ฟังก์ชัน Python คำนวณแบบ 100% Deterministic แล้วป้อนผลลัพธ์กลับมาให้ LLM สรุปคำตอบพร้อมอ้างอิงมาตรา
3. **Code Interpreter / Sandbox:**
   - ให้ LLM เขียนโค้ด Python เองเพื่อรันคำนวณ
   - *ข้อเสีย:* เพิ่ม Attack surface ด้านความปลอดภัยและโมเดล 3B มีความเสี่ยงเขียนสคริปต์ผิดพลาด

### 2.3 การส่งมอบน้ำหนักโมเดล (Weight Management & Serving Preparation)
1. **Merge LoRA Adapter เข้ากับ Base Model (ตัวเลือกที่เลือก):**
   - รวมน้ำหนัก Adapter เข้ากับ Base Model เป็น Standalone Weights (16-bit) เพื่อลด Overhead ในการรัน Agent และเตรียมความพร้อมสำหรับ Quantization (GGUF/AWQ) และ Serving (FastAPI/Docker) ในสัปดาห์ที่ 13
2. **คงโครงสร้าง Dynamic Adapter แยกส่วน:**
   - โหลด Base 4-bit แล้วสวม Adapter ตลอดเวลา
   - *ข้อเสีย:* เพิ่มความยุ่งยากเมื่อต้องแปลงไปใช้เอนจิน Production อื่นในอนาคต

### 2.4 การป้องกันคำถามนอกขอบเขตที่มี Keyword ทับซ้อน (OOS Guardrail)
1. **Pre-retrieval Intent Guardrail (ตัวเลือกที่เลือก):**
   - ตรวจจับคำถามภาษีนิติบุคคล, VAT, หรืออากรแสตมป์ ตั้งแต่ก่อนขั้นตอน Retrieval เพื่อสกัดปัญหา Keyword Overlap ที่ไปดึง Chunk เงินปันผล/หุ้นมาหลอกโมเดล (แก้ปัญหาเคส `test-018`)
2. **Prompt Negative Instructions:**
   - ใส่คำสั่งเตือนใน System Prompt อย่างเดียว
   - *ข้อเสีย:* ไม่สามารถการันตีได้ 100% ว่าโมเดลจะไม่ถูกเบี่ยงเบนความสนใจจากบริบทที่ดึงมา

---

## 3. การตัดสินใจ (Decision)

1. **โมเดลหลัก:** เลือกใช้ **Fine-tuned QLoRA Model (`models/qwen2.5-3b-thaitax-adapter`)** เป็น Generator และสมองหลักของ Agent ใน Phase 4
2. **การคำนวณภาษี:** ใช้กลยุทธ์ **Tool-assisted Calculation** โดยสร้างเครื่องมือ `calculate_tax()` ในภาษา Python ที่คำนวณตามตัวบทจริงอย่างแม่นยำ และมี Unit Tests กำกับ
3. **การจัดการน้ำหนัก:** ดำเนินการ **Merge LoRA Weights** เข้ากับ Base Model เป็น Standalone Checkpoint เพื่อเตรียมพร้อมสู่ Production Serving
4. **Guardrail:** เพิ่ม **Pre-retrieval Intent Filter** ในสัปดาห์ที่ 12 เพื่อคัดกรองขอบเขตภาษีเงินได้บุคคลธรรมดาอย่างรัดกุม

---

## 4. ผลที่ตามมาและแผนการดำเนินงาน (Consequences & Action Items)

1. **สัปดาห์ที่ 11 (Phase 4: Agent Loop + Tools):**
   - พัฒนาสคริปต์ Agent Loop แบบ Zero-dependency
   - สร้างโมดูล `src/agent/tools/tax_calculator.py` พร้อม Unit Tests ตรวจสอบกับเกณฑ์กรมสรรพากร
   - ออกแบบ Tool Schema ให้โมเดล Fine-tuned สกัดตัวแปรออกมาในรูปแบบ JSON ได้เสถียร
2. **สัปดาห์ที่ 12 (Guardrails & Red-team):**
   - พัฒนาโมดูล Intent Filter ดักจับคำถาม Out-of-Scope ล่วงหน้า
   - ทดสอบ Adversarial Test Set 30+ ข้อ
3. **การส่งมอบใน Week 10 (Closure):**
   - อัปเดตเช็กลิสต์ใน `docs/thai-tax-assistant-plan.md`
   - จัดทำ Release Tag `finetune-eval` บน GitHub พร้อมแนบ Scorecard จาก EXP-009
