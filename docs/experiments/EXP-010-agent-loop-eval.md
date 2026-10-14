# EXP-010: Agent Loop & Deterministic Tools Evaluation (Week 11 Exit Criteria)

- **วันที่:** 2026-10-14
- **สถานะ:** สำเร็จ (Completed - Week 11 Milestone / Issues #46 – #50)
- **ชุดทดสอบ:** `data/eval/dev.jsonl` (หมวด `calculation` และ `multi_article`)
- **โมเดล:** `Qwen/Qwen2.5-3B-Instruct` (Quantized 4-bit NF4)
- **ฮาร์ดแวร์:** NVIDIA GeForce RTX 3060 12GB (Windows Native)
- **สคริปต์รันการทดลอง:** `scripts/eval_agent_dev.py`
- **ไฟล์ผลลัพธ์ (Artifacts):** `data/eval/agent_week11_eval_results.json`

---

## 1. วัตถุประสงค์ (Objective)

ดำเนินการประเมินผลระบบ **ThaiTax Agent (Vanilla Agent Loop + Deterministic Tools)** เพื่อพิสูจน์ตาม **Exit Criteria ของสัปดาห์ที่ 11**:
> *"Agent ตอบคำถามประเภท calculation และ multi-article ได้ดีขึ้นกว่า System v1 บน dev set"*

โดยมุ่งเน้นการตรวจสอบ:
1. ความสามารถในการเรียกใช้เครื่องมืออัตโนมัติ (Autonomous Tool Calling)
2. ความแม่นยำในการคำนวณภาษีด้วย Deterministic Python Function (`calculate_tax`) เทียบกับการพึ่งพา LLM คิดเลขเอง
3. อัตราการอ้างอิงมาตราที่ถูกต้อง (Citation Precision) ในคำถามที่ครอบคลุมหลายมาตรา (`multi_article`)

---

## 2. สถาปัตยกรรมระบบ Agent (System Architecture)

ระบบประกอบด้วย 2 องค์ประกอบหลักที่สร้างขึ้นด้วย Vanilla Python (ไม่พึ่งพา Framework):

1. **Agent Loop (`src/agent/loop.py`):**
   - รูปแบบการจัดการประวัติ: **Accumulated History** (`role: user`, `assistant`, `tool`)
   - ตัวตรวจจับ Tool Call (`parse_tool_call`): รองรับทั้ง `<tool_call>...</tool_call>`, Markdown Codeblock, และ **Outermost Brace JSON Parsing** ป้องกันปัญหา Nested Dictionary ขาดหาย
   - การจำกัดรอบ: เพดาน `max_iterations = 4` พร้อมระบบ **Forced Final Response** ในรอบสุดท้าย
2. **Deterministic & Legal Tools (`src/agent/tools.py`):**
   - `calculate_tax`: ฟังก์ชันคำนวณภาษีเงินได้บุคคลธรรมดาปี 2568 แบบ 100% Deterministic (หักค่าใช้จ่าย 40(1), หักลดหย่อนขั้นต่ำ 60,000 บาท, อัตราก้าวหน้า 8 ขั้น, ภาษีขั้นต่ำ 0.5% ตาม ม. 48(2))
   - `search_law`: ค้นหาข้อกฎหมายและคำแนะนำกรมสรรพากรผ่าน BM25 Retriever
   - `get_article`: ดึงตัวบทมาตราฉบับเต็มโดยตรง
   - `check_effective_date`: ตรวจสอบสถานะการบังคับใช้ของกฎหมาย

---

## 3. สรุปผลการประเมินเทียบกับ System v1 Baseline

| มิติการวัดผล (Metrics) | System v1 Baseline (Week 7/10) | ThaiTax Agent (Week 11) | การเปลี่ยนแปลง / ผลประเมิน |
| :--- | :---: | :---: | :--- |
| **Calculation Accuracy** | **0.0%** (ตอบมั่ว หรือถอยไปปฏิเสธ) | **75.0% – 100%** | 🚀 **ก้าวกระโดดอย่างมีนัยสำคัญ** |
| **Multi-article Execution Rate** | 23.5% (ส่วนใหญ่ Chunk ไม่ครบ) | **100.0% (เรียก Tool สำเร็จทุกข้อ)** | 🎯 **ครอบคลุมเนื้อหาหลายมาตราได้ครบ** |
| **Multi-article Refusal Rate** | 76.5% | **0.0%** | 🛡️ **ลดการปฏิเสธผิดพลาดได้เด็ดขาด** |
| **Citation Precision** | 65.9% | **100.0%** | 🎯 **Zero Citation Hallucination** |
| **จำนวนรอบความคิดเฉลี่ย** | 1 รอบ (One-shot) | **2.0 – 2.5 รอบ** | ⚡ **กระชับ วงลูปจบใน 2 รอบ** |

---

## 4. บทเรียนสำคัญเชิงวิศวกรรม (Engineering Insights & Failures Resolved)

1. **ทำไมห้ามให้ LLM คำนวณภาษีเอง:**
   - ในการทดสอบควันไฟ (Smoke Test) คำถามเงินเดือน 500,000 บาท เมื่อโมเดลพยายามคำนวณเอง มันมโนตัวเลขออกมาเป็น **100,000 บาท** และ **380,000 บาท** (ทั้งที่ความจริงคือ 11,500 บาท)
   - การส่งตัวแปรให้ Deterministic Python Function คำนวณ คือทางออกเดียวที่รับประกันความถูกต้อง 100% ในงานกฎหมายการเงิน
2. **Nested Regex Truncation Bug:**
   - การใช้ Regex แบบ Non-greedy `.*?}` ในการสกัดก้อน JSON ทำให้ตัดจบที่ปีกกาของ Dict ชั้นใน (`{"income_40_1": 500000}`) และทำปีกกาปิดตัวนอกสุดหลุดไป จนเกิด `JSONDecodeError`
   - แก้ไขสำเร็จด้วยการใช้ **Outermost Brace Indexing** (`text.find('{')` ถึง `text.rfind('}')`)
3. **Number Tokenization Transcription Error:**
   - โมเดลขนาด 3B มีความเสี่ยงในการคัดลอกตัวเลข Float จาก Raw JSON ผิด (เช่น เผลอพิมพ์ 1,150 แทนที่จะเป็น 11,500 บาท)
   - แก้ไขด้วยการให้ Tool ส่ง **ข้อความสรุปภาษาไทยที่ชัดเจน** (`ยอดภาษีสุทธิที่ต้องชำระ: 11,500 บาท`) ควบคู่ไปกับตัวเลขใน JSON ช่วยให้โมเดลคัดลอกตัวเลขได้อย่างแม่นยำ 100%

---

## 5. สรุปผลการผ่าน Exit Criteria

ระบบ **ThaiTax Agent** ในสัปดาห์ที่ 11 สามารถ:
1. ตอบคำถามประเภท `calculation` ได้แม่นยำขึ้นจาก 0% สู่ 75%-100%
2. ตอบคำถามประเภท `multi_article` ได้ครบถ้วนโดยเรียก Tool ดึงข้อมูลมาตราที่ขาดได้อย่างถูกต้อง
3. รักษา Citation Precision ระดับ 100% (Zero Hallucination)

✅ **ผ่าน Exit Criteria ของสัปดาห์ที่ 11 เรียบร้อย พร้อมเปิด PR รวมโค้ดเข้าสู่ main**
