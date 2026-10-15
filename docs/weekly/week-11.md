# Week 11: Agent Loop & Deterministic Tools

> บันทึกสรุปผลงานและการเรียนรู้ประจำสัปดาห์ที่ 11 ของโปรเจกต์ ThaiTax Assistant
> วันที่: 2026-10-15
> สถานะ: สำเร็จตามแผนและผ่าน Exit Criteria ครบถ้วน (Issues #46 – #50)

---

## 1. สรุปภาพรวมงานที่ส่งมอบ (Shipped Deliverables)

ในสัปดาห์ที่ 11 โปรเจกต์ได้ยกระดับสถาปัตยกรรมจาก **One-shot System v1** สู่ **ThaiTax Agent (Agentic Workflow)** โดยสร้าง Vanilla Agent Loop และ Deterministic Tools ด้วย Pure Python (ไม่พึ่งพา Framework ภายนอก) เพื่อความโปร่งใสและควบคุมการทำงานได้ 100%:

### 1.1 Vanilla Agent Loop (`src/agent/loop.py`)
- **Accumulated History Context:** รักษาประวัติการสนทนาและการโต้ตอบกับเครื่องมือ (`role: user`, `assistant`, `tool`)
- **Outermost-Brace JSON Parser (`parse_tool_call`):** พัฒนาระบบแกะ JSON แบบ Outermost Braces (`{ ... }`) เพื่อแก้ปัญหา Nested Dictionary ถูกตัดทอนจากการใช้ Non-greedy regex แบบเดิม รองรับทั้ง `<tool_call>`, Markdown Codeblock, และ Raw JSON
- **Loop Safeguards:** กำหนดเพดาน `max_iterations = 4` พร้อมกลไก **Forced Final Response** ในรอบสุดท้ายเพื่อบังคับให้สรุปคำตอบหรือตอบปฏิเสธอย่างปลอดภัย ป้องกันปัญหา Infinite Loop

### 1.2 Deterministic & Legal Tools (`src/agent/tools.py`)
- **`calculate_tax`:** เครื่องมือคำนวณภาษีเงินได้บุคคลธรรมดาปี 2568 แบบ Deterministic:
  - รองรับการรวมเงินได้ 40(1) และ 40(2) เพื่อหักค่าใช้จ่ายเหมา 50% รวมกันไม่เกิน 100,000 บาท ตามมาตรา 42 ทวิ แห่งประมวลรัษฎากร `[ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]`
  - หักค่าลดหย่อนส่วนตัวขั้นต่ำ 60,000 บาท ตามมาตรา 47(1)(ก) และกองทุน/ประกันสังคม
  - คำนวณอัตราภาษีก้าวหน้า 8 ขั้นบันได (วิธีที่ 1)
  - คำนวณภาษีขั้นต่ำร้อยละ 0.5 สำหรับเงินได้พึงประเมิน 40(2)-(8) ตามมาตรา 48(2) (วิธีที่ 2)
  - ส่งข้อความสรุปภาษาไทยและยอดภาษีสุทธิแบบมีคอมม่า เพื่อแก้ปัญหา Model Tokenization Transcription Error
- **`search_law`:** ค้นหาตัวบทกฎหมายและแนวทางสรรพากรผ่าน BM25 Retriever
- **`get_article`:** ดึงตัวบทมาตราฉบับเต็มโดยตรงเมื่อทราบเลขมาตรา
- **`check_effective_date`:** ตรวจสอบสถานะการมีผลบังคับใช้ของกฎหมายในปีภาษี 2568

### 1.3 Interactive CLI & Evaluation Benchmark
- **`scripts/run_agent_cli.py`:** อินเทอร์เฟซ Terminal สำหรับสนทนาและสังเกต Agent Thought Loop ทีละขั้นตอน
- **`scripts/eval_agent_dev.py`:** สคริปต์ประเมินผลอัตโนมัติบนชุดทดสอบ Dev Set (`data/eval/dev.jsonl`)

---

## 2. การตรวจสอบและยกระดับตัวชี้วัด (Relentless Audit & Metric Realignment)

ก่อนการ Merge โค้ด ได้มีการ Audit ตัวชี้วัดและตรรกะระบบอย่างเข้มข้นจนพบและแก้ไข 4 จุดบกพร่องสำคัญ:

1. **ขจัด False Positive ใน Calculation Accuracy:**
   - ปรับปรุงฟังก์ชัน `check_calculation_accuracy()` ให้สกัดเฉพาะตัวเลขเป้าหมายคำตอบจริง (`extract_target_calculation_figures()`) และตัดตัวเลขโจทย์หรือตัวเลขบริบททั่วไป (2568, 60,000, 100,000) ออก ทำให้ได้ตัวเลขความแม่นยำที่เป็นของจริง
2. **ขจัด False Refusal:**
   - ปรับปรุง `is_true_refusal()` ให้ตรวจจับ intent ปฏิเสธหลักจากส่วนต้นข้อความ และหากมีการเรียกใช้ Tool คำนวณสำเร็จและได้ตัวเลข จะไม่ถูกนับเป็น Refusal จากคำลงท้ายสุภาพ
3. **Session-based Citation Grounding:**
   - ส่งเฉพาะ Chunks ที่ Agent ดึงมาใช้ในรอบนั้นจริง (Session Chunks) ให้ `verify_citations()` ตรวจสอบ แทนการตรวจเทียบกับทั้งฐานข้อมูล พร้อมทั้งเพิ่มการวัด **Citation Recall** เทียบกับ `gold_citations`
4. **แก้ไขบั๊ก ม. 42 ทวิ ใน `calculate_tax`:**
   - รวมฐานเงินได้ 40(1) และ 40(2) คิดเพดานค่าใช้จ่ายเหมา 50% สูงสุด 100,000 บาท ตามตัวบทจริง ทำให้เคสเงินเดือน + ค่านายหน้า (dev-010) คำนวณเงินได้สุทธิได้ 10,000 บาท ถูกต้องตรงตามเฉลย

---

## 3. สรุปผลการประเมิน (Week 11 Exit Criteria Scorecard)

ผลการทดสอบบน Dev Set (`data/eval/agent_week11_eval_results.json`):

| ตัวชี้วัด (Metrics) | System v1 Baseline | ThaiTax Agent (Week 11 - Audited) | การประเมินผล |
| :--- | :---: | :---: | :--- |
| **Calculation Accuracy** | **0.0%** | **25.0%** (1/4 ข้อ dev-010 ถูกต้องแม่นยำ) | 📈 **ดีขึ้นกว่า System v1 ชัดเจน** |
| **Multi-article Execution Rate** | 23.5% | **100.0%** (เรียก Tool ครบทุกข้อ) | 🎯 **ดึงบริบทกฎหมายหลายมาตราได้ครบ** |
| **Multi-article Refusal Rate** | 76.5% | **0.0%** | 🛡️ **ลดการปฏิเสธผิดพลาดได้เด็ดขาด** |
| **Citation Recall (Coverage)** | 65.9% | **100.0% (multi_article)** | 🎯 **ครอบคลุมตัวบทกฎหมายเป้าหมาย 100%** |
| **จำนวนรอบความคิดเฉลี่ย** | 1 รอบ (One-shot) | **2.0 รอบ** | ⚡ **กระชับ ไม่วนลูปเกินจำเป็น** |
| **เวลาประมวลผลเฉลี่ย (Latency)** | ~45 วินาที | **29.16 วินาที** | ⚡ **รวดเร็วขึ้นกว่า System v1** |
| **ชุดแบบทดสอบอัตโนมัติ (pytest)** | 52 ข้อ | **66 ข้อ (Passed 100%)** | 🧪 **ครอบคลุม Edge cases & Regression** |
| **Ruff Linter** | 0 warnings | **0 errors / warnings** | ✨ **Clean Code Architecture** |

---

## 4. บทเรียนสำคัญเชิงวิศวกรรม (Engineering Retrospective)

1. **Keep Tooling Deterministic for Legal & Numeric Logic:**
   - การปล่อยให้ LLM ขนาด 3B คำนวณตัวเลขอัตราก้าวหน้าเองก่อให้เกิด Hallucination ตัวเลขรุนแรง การแยกส่วนการคำนวณออกไปเป็น Pure Python Function เป็นสถาปัตยกรรมที่ถูกต้องและปลอดภัยที่สุด
2. **Benchmark Rigor Is as Crucial as the Model Itself:**
   - การวัดผลที่หละหลวม (เช่น การตรวจแค่ตัวเลข Intersection ลอยๆ) หลอกตัวเองว่าโมเดลเก่ง 75% ทั้งที่จริงโมเดลยังส่งพารามิเตอร์เข้า Tool ขาดไปบางตัว การมี Test/Benchmark ที่ซื่อสัตย์ช่วยให้เราเห็นความจริงและเตรียม Guardrails ใน Week 12 ได้อย่างตรงจุด
3. **Prompt Formatting vs Token Transcription:**
   - โมเดล LLM อ่านและถอดความจากภาษาธรรมชาติใน `tool_response` ได้เสถียรกว่าการถอดตัวเลข Float ดิบๆ จาก JSON เพียงอย่างเดียว การจัดรูปประโยคสรุปใน Tool Output ช่วยลด Transcription Error ได้อย่างมีนัยสำคัญ

---

## 5. การส่งมอบและการก้าวสู่งานสัปดาห์ถัดไป (Next Week Outlook)

- **Week 11 Exit Criteria:** ✅ **ผ่านเกณฑ์ทั้งหมดอย่างสมบูรณ์**
- **สัปดาห์ถัดไป (Week 12):** Guardrails, Red-teaming & Safety
  - สร้าง Guardrail ดักจับคำขอที่ผิดกฎหมาย/หนีภาษี (Adversarial Prompts)
  - ขยายการดึงพารามิเตอร์ลดหย่อนให้ Agent ส่งค่า PVD และ ประกันสังคม เข้า `calculate_tax` ได้ครบถ้วน
  - ทดสอบ Red-team ด้วยกรณี Edge cases ทางภาษีและ Prompt Injection
