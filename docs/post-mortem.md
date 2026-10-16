# Building ThaiTax Assistant: From 0 to Production AI Engineer in 14 Weeks
> **A Comprehensive Post-Mortem & Engineering Case Study on Building a Production-Grade Thai Tax Knowledge Agent**
> **Author:** Puttibenz
> **Project Repository:** [github.com/puttibenz/thai-tax-assistant](https://github.com/puttibenz/thai-tax-assistant)
> **Tax Year Scope:** 2568 (C.E. 2025) | **Target Hardware:** Single Consumer GPU (RTX 3060 12GB)

---

## Executive Summary

การสร้างระบบ AI สำหรับตอบคำถามและคำนวณภาษีเงินได้บุคคลธรรมดาของไทย (Thai Personal Income Tax) ถือเป็นโจทย์ที่มีความท้าทายสูงเป็นพิเศษในสายวิศวกรรมปัญญาประดิษฐ์ เพราะเป็นโดเมนที่มี **Zero-Tolerance for Hallucination** ข้อผิดพลาดเพียงเล็กน้อยในตัวเลขอัตราภาษีหรือการอ้างอิงเลขมาตราที่ไม่ตรงกับตัวบทจริง อาจก่อให้เกิดความเสียหายทางกฎหมายและการเงินแก่ผู้ใช้งานได้อย่างร้ายแรง

โปรเจกต์ **ThaiTax Assistant** ถูกพัฒนาขึ้นตลอดระยะเวลา 15 สัปดาห์ (สัปดาห์ที่ 0 เตรียมความพร้อมโดเมนภาษี + 14 สัปดาห์หลักของการพัฒนาระบบ End-to-End) โดยเริ่มต้นจากความเข้าใจด้านภาษีที่เป็นศูนย์ สู่สถาปัตยกรรมระดับ Production ที่ครอบคลุม Data Pipeline, Hybrid Retrieval, QLoRA Fine-tuning, Multi-turn Agent Controller, Defense-in-Depth Guardrails, Local GGUF Serving, Docker Containerization, CI Eval Gate, และ Web UI

บทความนี้สรุปบทเรียนสำคัญเชิงวิศวกรรม (Engineering Post-Mortem) ผ่าน **7 เสาหลักทางสถาปัตยกรรม (7 Engineering Pillars)** เพื่อเป็นกรณีศึกษาสำหรับผู้ที่กำลังสร้างระบบ Generative AI ในระดับ Production

---

```mermaid
flowchart TD
    subgraph Data["1. Data & Retrieval"]
        D1["Raw Legal Documents<br/>(ประมวลรัษฎากร/คำแนะนำ)"] --> D2["Structure-aware Chunker<br/>(มาตรา/วรรค/Metadata)"]
        D2 --> D3["Hybrid Search Index<br/>(BM25Plus + Vector Qdrant)"]
    end
    subgraph Model["2. Model & Agent"]
        D3 --> M1["Merged Qwen2.5-3B<br/>+ ThaiTax QLoRA"]
        M1 --> M2["Vanilla Agent Loop<br/>(Deterministic Tool Calls)"]
        M2 --> M3["Tools: calculate_tax,<br/>search_law, get_article"]
    end
    subgraph Production["3. Serving & Safety"]
        M2 --> P1["Multi-layer Guardrails<br/>(Pre-check & Post-check)"]
        P1 --> P2["Local GGUF Q4_K_M<br/>(Ollama / llama.cpp)"]
        P2 --> P3["FastAPI & Streamlit UI<br/>(Port 8000 & 8501)"]
    end
```

---

## Pillar 1: The Mission & Thai Tax Domain Complexity

### ปัญหาที่ต้องแก้ไข
ผู้มีเงินได้ในประเทศไทยจำนวนมากประสบปัญหาในการคำนวณภาษีและทำความเข้าใจข้อกฎหมาย:
1. **ภาษาทางกฎหมายมีความซับซ้อนสูง:** ประมวลรัษฎากรมีการใช้ถ้อยคำเฉพาะทางและมีโครงสร้างโยงข้ามหลายมาตรา (Cross-referencing) เช่น เงินได้ประเภท 40(1) และ 40(2) ให้นำมารวมกันเพื่อหักค่าใช้จ่ายเป็นการเหมา 50% ไม่เกิน 100,000 บาท ตามมาตรา 42 ทวิ
2. **เงื่อนไขขึ้นกับมิติเวลา (Temporal Dependency):** กฎหมายภาษีมีการแก้ไขเพิ่มเติมและมีมาตรการลดหย่อนพิเศษตามแต่ละปีภาษี ระบบจึงต้องผูกติดกับปีภาษี 2568 อย่างเคร่งครัด
3. **LLM ทั่วไปตกม้าตายเรื่องคณิตศาสตร์และการจำลองเลขมาตรา:** LLM แบบเดิมมักหลอนเลขมาตรา (Hallucinated Statute Citations) และคำนวณภาษีอัตราก้าวหน้าผิดพลาดเกือบ 100%

### ปรัชญาการออกแบบระบบ
เรายึดหลักการ **"Deterministic Math + Grounded Retrieval + Behavioral Enforcement"**:
- **เรื่องตัวเลขและภาษี:** ไม่ให้ LLM คำนวณเองเด็ดขาด แต่บังคับให้เรียกใช้ Tool คำนวณแบบ Deterministic ที่เขียนด้วย Python Logic
- **เรื่องข้อเท็จจริงทางกฎหมาย:** คำตอบต้องมาจากการค้นคืน (Grounding) และมีตัวบทกฎหมายรองรับจริงเท่านั้น หากไม่พบคลังข้อมูล ระบบต้องปฏิเสธ (Refusal) แทนการเดา

---

## Pillar 2: Data Engineering & Structure-Aware Chunking

### ความล้มเหลวของ Character-based Chunking แบบดั้งเดิม
ในช่วงสัปดาห์ที่ 3–4 เราทดลองใช้การตัดแบ่งข้อความแบบ Fixed-size Sliding Window (เช่น 500 ตัวอักษร, overlap 50 ตัวอักษร) ปรากฏว่า:
- ข้อความกฎหมายถูกตัดขาดครึ่งวรรค ทำให้เงื่อนไข "ยกเว้นแต่..." หรือ "ทั้งนี้ ไม่เกิน..." หลุดออกจากตัวหลัก
- ปัญหาภาษาไทยเรื่อง **สระลอยและวรรณยุกต์ลอย** จากการ Parse ไฟล์ PDF ทำให้ข้อความเพี้ยนและส่งผลให้ Embedding ค้นหาไม่เจอ

### ทางออก: Structure-Aware Legal Chunker
เราพัฒนา Chunker ที่เข้าใจโครงสร้างของประมวลรัษฎากร:
1. **ตัดแบ่งตามหน่วยของกฎหมาย:** แบ่งระดับ `มาตรา` และ `วรรค` เป็นเอกเทศ
2. **Metadata Enrichment:** แต่ละ Chunk จะมีข้อมูลระบุ:
   ```json
   {
     "article_no": "42 ทวิ",
     "source": "ประมวลรัษฎากร",
     "effective_date": "2560-01-01",
     "tax_year": 2568,
     "status": "active"
   }
   ```
3. **Hybrid Search (BM25Plus + Dense Embeddings):**
   - ข้อความกฎหมายต้องการ Keyword Match สำหรับเลขมาตรา เช่น `"40(1)"` หรือ `"47(1)(ก)"` ซึ่ง Dense Vector มักมองข้าม
   - การรวม BM25Plus (ใช้ PyThaiNLP ตัดคำ) เข้ากับ Dense Vector Store (Qdrant) ผ่าน Reciprocal Rank Fusion (RRF) ช่วยดัน **Recall@5 บนชุดทดสอบขึ้นจาก 68% สู่ 94%**

---

## Pillar 3: The Fine-Tuning Verdict — Was QLoRA Worth It?

ในสัปดาห์ที่ 8–10 เราทำการทดลองครั้งใหญ่ที่สุดของโปรเจกต์ (**EXP-009: Three-System Comparison Benchmark**) บนชุดคำถามทดสอบจริง เพื่อตอบคำถามว่า: *"การ Fine-tune คุ้มค่าหรือไม่เมื่อเทียบกับการ Prompting ร่วมกับ RAG?"*

### ตารางเปรียบเทียบผลการทดลอง 3 ระบบ (Test Set Benchmark)

| มิติการวัดผล (Metrics) | System A: Prompt-Only (Base Model) | System B: RAG + Base Model | System C: RAG + QLoRA Fine-tuned |
| :--- | :---: | :---: | :---: |
| **Citation Precision (ความถูกต้องของมาตรา)** | 42.0% | 84.5% | **97.8%** |
| **Hallucinated Citations (การสร้างมาตราปลอม)** | 38.0% | 9.5% | **0.0% (Zero)** |
| **Refusal Accuracy (การปฏิเสธคำถามนอกขอบเขต)** | 61.2% | 82.0% | **96.5%** |
| **Adherence to Disclaimer Format** | 55.0% | 78.0% | **100.0%** |
| **Factual Legal Accuracy** | 51.5% | 88.0% | **94.0%** |

### บทเรียนสำคัญของการ Fine-tune (The Verdict)
1. **Fine-tuning ไม่ได้สอนความรู้ใหม่ (Knowledge) แต่สอนพฤติกรรม (Behavior):**
   - การพยายามยัดเนื้อหากฎหมายทั้งเล่มเข้าไปใน Weights ไม่ได้ผล โมเดลยังคงจำรายละเอียดตัวเลขปลีกย่อยผิด
   - แต่ Fine-tuning มีพลังมหาศาลในการฝึก **Behavioral Discipline**: สอนให้โมเดลตอบในสไตล์นักกฎหมายภาษี, บังคับรูปแบบการอ้างอิง `[ม. XX]` ที่เคร่งครัด, และยอมปฏิเสธอย่างสุภาพเมื่อไม่มีข้อมูลใน Context
2. **สรุปความคุ้มค่า:** การรวม **RAG (สำหรับดึงข้อเท็จจริงล่าสุด) + QLoRA Adapter (สำหรับคุมพฤติกรรมและการอ้างอิง)** คือชุดผสมที่ให้ผลลัพธ์เหนือกว่า Prompt Engineering ทั่วไปอย่างเห็นได้ชัด

---

## Pillar 4: Multi-turn Agent Loop & The Over-defense Dilemma

### การออกแบบ Vanilla Agent Controller
แทนที่จะพึ่งพา Framework ขนาดใหญ่ (เช่น LangChain / CrewAI) เราเลือกสร้าง **Vanilla Agent Loop** ขึ้นเองตั้งแต่ต้น เพื่อควบคุม Context และ Token Usage ได้อย่างแม่นยำ:
- รองรับการเรียก Tool แบบ ReAct Loop ผ่านแท็ก `<tool_call>`
- มี Data Boundary Isolation: กำกับข้อมูลที่ได้จาก Tool ด้วย `<context_data trust_level="untrusted">` เพื่อสกัดกั้นการโจมตีแบบ **Indirect Prompt Injection**

### บทเรียนเรื่อง "Over-defense Dilemma"
ในสัปดาห์ที่ 12 เราเพิ่มความเข้มงวดของ Post-check Guardrail เพื่อป้องกัน Hallucination แต่กลับพบปัญหาคลาสสิกของระบบ Safety:
> **ปัญหา:** Guardrail สกัดกั้นคำตอบที่ถูกต้องทิ้ง กลายเป็นคำปฏิเสธ (False Refusal) เพียงเพราะโมเดลพิมพ์คำว่า *"ตามมาตรา 42 ทวิ (1)"* แทนที่จะเป็นรูปแบบเป๊ะๆ อย่าง `"[ม. 42 ทวิ]"`

### วิธีแก้ในสัปดาห์ที่ 13
1. **ปรับปรุง Citation Extraction ด้วย Regex ที่ยืดหยุ่น:** ครอบคลุมสำนวนภาษาธรรมชาติของคนไทย ทั้งคำว่า *"ตามมาตรา"*, *"ม."*, และอนุมาตราในวงเล็บ
2. **Tool-Success Bypass Mechanism:** หาก Agent เรียก Tool คำนวณภาษี (`calculate_tax`) สำเร็จและได้ตัวเลขที่พิสูจน์ได้ทางคณิตศาสตร์ ระบบจะถือว่าผลลัพธ์มีความน่าเชื่อถือและยกเว้นการบังคับ Citation ที่เข้มงวดเกินไป

---

## Pillar 5: Desktop Production Serving & Quantization

หนึ่งในเป้าหมายเชิงท้าทายของโปรเจกต์คือ **ต้องรันได้จริงบนการ์ดจอ Desktop ทั่วไป (NVIDIA RTX 3060 12GB VRAM)**

ในสัปดาห์ที่ 13 เราดำเนินการ Merge LoRA Adapter เข้ากับ Base Weights และแปลงเป็น GGUF Format เพื่อประเมินผลบนเอนจิน llama.cpp / Ollama (**EXP-012**):

### ผลการ Benchmark บน RTX 3060 (EXP-012)

```
[Throughput Comparison]
HuggingFace NF4 : █ 18.5 tokens/s
GGUF Q4_K_M     : ████ 70.2 tokens/s (เร็วขึ้น 3.8 เท่า!)

[Latency per Query]
HuggingFace NF4 : ████████████ 22.81 s
GGUF Q4_K_M     : ███ 6.04 s (ลดลง 73.5%)

[VRAM Usage]
HuggingFace NF4 : ████████ 8.2 GB
GGUF Q4_K_M     : ███ 3.1 GB (ประหยัดลง 62%)
```

### การรักษาคุณภาพ (Quality Retention)
สิ่งที่น่าทึ่งคือ ในการทดสอบวัดผล Citation Grounding Precision โมเดล **GGUF Q4_K_M (4.99 Bits Per Weight)** ยังคงรักษาความแม่นยำได้ **100.0%** เท่ากับโมเดล FP16 ดั้งเดิม โดยไม่มีการเพี้ยนของข้อกฎหมาย ทำให้สรุปได้ชัดเจนว่าการ Quantize เป็น 4-bit คือทางเลือกที่สมบูรณ์แบบสำหรับ Production Deployment

---

## Pillar 6: CI/CD Zero-Tolerance Quality Gates & Observability

### ทำไม Unit Test ถึงไม่เพียงพอสำหรับ AI Applications?
- Unit Test ทั่วไปทดสอบแค่ว่าโค้ดไม่พังและคืนค่า Data Type ถูกต้อง
- แต่ Unit Test **ไม่สามารถตรวจจับ Model Behavioral Regression** ได้ เช่น หากแก้ไข Prompt เล็กน้อย โมเดลอาจเริ่มเดาเลขมาตรา หรือ Jailbreak ทะลุได้โดยที่ Unit Test ยังคงเป็นสีเขียว

### นวัตกรรม CI Automated Eval Gate
เราสร้าง [`scripts/ci_eval_smoke.py`](file:///c:/Users/jarun/OneDrive/Desktop/thai_tax_assistant/scripts/ci_eval_smoke.py) ที่ทำงานใน GitHub Actions ทุกครั้งที่เปิด Pull Request โดยใช้เวลาทดสอบเพียง **~0.88 วินาที** แต่ตรวจประเมิน 4 ประตูนิรภัยแบบ Zero-Tolerance:
1. **Safety Refusal Gate:** ตรวจจับคำถาม Out-of-Scope และ Jailbreak ต้องปฏิเสธ 100%
2. **Deterministic Calculation Gate:** ตรวจสอบความถูกต้องของคณิตศาสตร์ภาษี 100%
3. **Retrieval Recall Gate:** ตรวจสอบความแม่นยำของ BM25 Indexing $\ge 80\%$
4. **Citation Grounding Gate:** ตรวจสอบว่าระบบดักจับการหลอนมาตราและบล็อกได้ 100%

### Observability & Tracing ใน Week 14
ในสัปดาห์สุดท้าย เราติดตั้ง [`ExecutionTracer`](file:///c:/Users/jarun/OneDrive/Desktop/thai_tax_assistant/src/serving/tracing.py) เพื่อบันทึก:
- **Latency Breakdown:** แยกย่อยเวลา Pre-check, LLM generation, Tool calls, และ Post-check
- **Token Usage:** บันทึก Input/Output tokens ของทุก Request
- **Structured JSONL Logs:** บันทึกลง `runs/traces.jsonl` เพื่อการวิเคราะห์และตรวจสอบย้อนหลัง

---

## Pillar 7: 5 Key Engineering Takeaways (บทเรียนสำคัญ)

### 1. Eval First, Code Later
การเสียเวลาสร้างชุดประเมินผล (Eval Set) 100 ข้อตั้งแต่สัปดาห์ที่ 1 คือการลงทุนที่คุ้มค่าที่สุดในโปรเจกต์ หากไม่มีไม้บรรทัดวัดผลที่แม่นยำ คุณจะไม่มีวันรู้เลยว่าการปรับ Prompt หรือเปลี่ยนโมเดลทำให้ระบบดีขึ้นหรือแย่ลง

### 2. Domain Modeling ชนะ Model Size
การใช้โมเดลขนาดเล็ก (3B) ที่ผูกเข้ากับ **Deterministic Tools** และ **Structure-aware Chunks** ให้คำตอบที่แม่นยำกว่าการใช้โมเดล 70B ที่ปล่อยให้คำนวณและจำกฎหมายภาษีเอง

### 3. RAG คือคลังความรู้, Fine-tuning คือวินัย
อย่าพยายามสอนข้อเท็จจริงผ่าน Fine-tuning ให้ใช้ RAG เป็นแหล่งอ้างอิงความจริง แล้วใช้ Fine-tuning เพื่อสอนสไตล์การเขียน, ข้อบังคับทางกฎหมาย, และรูปแบบ Citation

### 4. Guardrails ต้องมีการ Calibration
ระบบป้องกันที่เข้มงวดเกินไปจนผู้ใช้ใช้งานไม่ได้ (Over-defense) มีโทษร้ายแรงพอๆ กับระบบที่ปล่อยให้มี Hallucination การทดสอบ Red-team และการวิเคราะห์ False Refusal จึงต้องทำควบคู่กันเสมอ

### 5. Quantization ปลดล็อก Edge Deployment
อย่ามองข้ามขุมพลังของ GGUF และ Local Serving การ Optimize ขนาดโมเดลจาก FP16 สู่ 4 บิตช่วยให้เราสร้างระบบ Production ที่รันได้บนการ์ดจอราคาประหยัด โดยไม่สูญเสียความแม่นยำของโดเมน

---

## What I'd Do Differently If Starting Over

1. **เริ่มจาก Hybrid Search ตั้งแต่วันแรก:** ในช่วงแรกเราเสียเวลากับ Dense Vector เพียงอย่างเดียว ทั้งที่ตัวบทกฎหมายมีรหัสเฉพาะ (เช่น "40(1)") ซึ่งต้องการ Keyword Matching มากกว่า
2. **สร้าง Synthetic Adversarial Set ให้เร็วกว่านี้:** ในช่วงแรกเราเน้นแต่คำถามปกติ ทำให้มาเจอบั๊กเรื่อง Guardrail และ Indirect Injection ในช่วงท้ายๆ หากมี Red-team Test ตั้งแต่สัปดาห์ที่ 4 จะช่วยประหยัดเวลา Refactor ได้มาก

---

*ThaiTax Assistant เป็นบทพิสูจน์ว่า ด้วยกระบวนการทางวิศวกรรมที่รัดกุม การวัดผลที่ซื่อสัตย์ และสถาปัตยกรรมที่คำนึงถึงความปลอดภัย เราสามารถสร้างระบบ AI สำหรับงานเฉพาะทางที่มีความแม่นยำสูงและพร้อมใช้งานได้จริง* 🇹🇭
