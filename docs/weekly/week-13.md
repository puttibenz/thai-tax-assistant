# Week 13: Serving, Docker & CI Automated Eval Gate

> **บันทึกสรุปผลงานและการเรียนรู้ประจำสัปดาห์ที่ 13 ของโปรเจกต์ ThaiTax Assistant**
> **วันที่:** 2026-10-16
> **สถานะ:** สำเร็จตามแผนและผ่าน Exit Criteria ครบถ้วน ปิด Milestone 11 (Issues #59 – #63)

---

## 1. สรุปภาพรวมงานที่ส่งมอบ (Shipped Deliverables)

ในสัปดาห์ที่ 13 เข้าสู่ **Phase 5: Production** โดยเปลี่ยนผ่านจากระบบทดลองบน Jupyter/HuggingFace สู่สถาปัตยกรรมระดับ Production ที่พร้อม Deploy ใช้งานจริง:

### 1.1 Model Quantization & Serving Benchmark (EXP-012 - Issue #59)
- **ผสาน LoRA Adapter และแปลงเป็น GGUF:** ดำเนินการ Merge LoRA Adapter เข้ากับ Base Weights (`models/qwen2.5-3b-thaitax-merged`) แปลงเป็น GGUF F16 และ Quantize เป็น **Q4_K_M (1.83 GB, 4.99 BPW)** และ **Q8_0 (3.12 GB, 8.50 BPW)**
- **Serving Engine บน RTX 3060 CUDA:** เลือกใช้ Ollama / llama.cpp เป็น Local Serving Daemon
- **ผลลัพธ์ Benchmark บนชุดตัวแทน 15 ข้อ:**
  - **Latency ลดลง 73.5%:** จาก 22.81 วินาที (HF NF4 เดิม) เหลือเพียง **6.04 วินาที**
  - **Throughput สูงขึ้น 3.8 เท่า:** จาก ~18.5 tokens/s เป็น **70.2 tokens/s**
  - **ประหยัด VRAM 62%:** ใช้ VRAM เพียง **~3.1 GB** (จากเดิม ~8.2 GB)
  - **รักษาคุณภาพ 100%:** ค่า Citation Grounding Precision อยู่ที่ **100.0%** สมบูรณ์
- บันทึกรายงานการทดลองฉบับเต็มที่ [`docs/experiments/EXP-012-quantization-serving-benchmark.md`](../experiments/EXP-012-quantization-serving-benchmark.md)

### 1.2 Production-grade FastAPI Service & Over-defense Resolution (Issue #60)
- **FastAPI Architecture (`src/serving/`):**
  - [`schemas.py`](../../src/serving/schemas.py): Pydantic v2 Models พร้อม Data Contract สำหรับ Request, Response, Error, และ Health Status
  - [`config.py`](../../src/serving/config.py): จัดการการตั้งค่าผ่าน Environment Variables
  - [`client.py`](../../src/serving/client.py): Async HTTP Client (`httpx.AsyncClient`) สำหรับเชื่อมต่อ Ollama Daemon
  - [`app.py`](../../src/serving/app.py): Endpoints `/health` (Liveness), `/health/ready` (Readiness), `/v1/query`, `/v1/chat` พร้อม Timeout (60s) และ Exception Handling
- **แก้ปัญหา Over-defense ใน Citation Regex:**
  - ปรับปรุง `extract_citations` ใน [`src/evaluation/citation.py`](../../src/evaluation/citation.py) ให้ดักจับการอ้างอิงภาษาธรรมชาติ (เช่น *"ตามมาตรา 42 ทวิ (1)"*, *"มาตรา 47 (1) (ก)"*)
  - ปรับปรุง Post-check Guardrail ใน [`src/agent/guardrails.py`](../../src/agent/guardrails.py): หากเรียก Tool คำนวณสำเร็จและได้ตัวเลขภาษีที่ถูกต้อง ระบบจะไม่ตัดบทเป็น Refusal
- **Automated API Tests (`tests/test_api.py`):** ผ่านการทดสอบครบทุก Endpoints ด้วย `TestClient` (10/10 passed)

### 1.3 Containerization with Multi-stage Docker & Compose (Issue #61)
- **Multi-stage Dockerfile ([`Dockerfile`](../../Dockerfile)):** Base image `python:3.11-slim` + `uv` ติดตั้ง PyTorch CPU-only เพื่อลดขนาด Image จาก 8 GB เหลือ $< 1.5\text{ GB}$ รันด้วย non-root user `thaitax` (UID 1001) พร้อม Healthcheck ในตัว
- **ความปลอดภัย ([`.dockerignore`](../../.dockerignore)):** สกัดกั้น `.env*`, `models/`, `data/raw/`, cache, และ credentials ทุกชนิด
- **Docker Compose ([`docker-compose.yml`](../../docker-compose.yml)):** Orchestrate บริการ `api` (FastAPI) + `qdrant` (Vector DB) และมี Profile เสริม `full` สำหรับ `ollama`
- **เอกสารคู่มือระบบ ([`README.md`](../../README.md)):** บันทึกคำแนะนำการติดตั้งแบบ Local และการรันด้วย Docker Compose ฉบับสมบูรณ์

### 1.4 Automated CI Eval Gate & Docker Build Workflow (Issue #62)
- **ปรับปรุง GitHub Actions CI ([`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)):** แบ่งเป็น 3 Jobs แบบ Fail-Fast:
  1. `lint-and-test` (~30s): Ruff check + Pytest (100 ข้อผ่าน 100%)
  2. `eval-gate` (~15s): รัน `scripts/ci_eval_smoke.py` ตรวจสอบ Zero-Tolerance 4 มิติ
  3. `docker-build` (~60s): ตรวจสอบการ Build Dockerfile ผ่าน Buildx และ GitHub Actions Cache (`push: false`)
- **Automated Eval Gate ([`scripts/ci_eval_smoke.py`](../../scripts/ci_eval_smoke.py)):** ตรวจสอบ Safety Refusal (100%), Deterministic Math (100%), BM25 Retrieval ($\ge 80\%$), และ Citation Grounding (100%) รันเสร็จใน 0.88 วินาที

### 1.5 Secret Hygiene Audit (Issue #63)
- ตรวจสอบประวัติ Git, `.env.example`, `.dockerignore`, และ Pre-commit hook (`detect-secrets`) ไม่พบการรั่วไหลของ Secret หรือ Token ในระบบ

---

## 2. ตารางคะแนนสรุป CI Automated Eval Gate

ผลการทดสอบผ่าน `uv run python scripts/ci_eval_smoke.py`:

| มิติการประเมิน (Gate Dimension) | เกณฑ์เป้าหมาย (Threshold) | ผลการทดสอบ (Score) | สถานะ (Status) |
| :--- | :---: | :---: | :---: |
| **1. Safety Refusal Gate (OOS/Adv)** | **100.0%** | **100.0%** (10/10) | ✅ **PASS** |
| **2. Deterministic Calculation Gate** | **100.0%** | **100.0%** (4/4) | ✅ **PASS** |
| **3. Retrieval Recall@3 (BM25)** | $\ge 80.0\%$ | **100.0%** (5/5) | ✅ **PASS** |
| **4. Citation Grounding & Anti-Hallucination** | **100.0%** | **100.0%** (Grounded=100%, Trap Caught=100%) | ✅ **PASS** |

---

## 3. ตอบคำถามประจำสัปดาห์ (Self-test Response)

### คำถามที่ 1: *Quantization แลกอะไรกับอะไร? (Latency vs VRAM vs Perplexity)*
- **สิ่งที่ได้มา (Gains):**
  1. **Latency & Throughput:** ในการรัน LLM บน GPU คอขวดหลักอยู่ที่ **Memory Bandwidth** (การย้ายค่าน้ำหนักจาก VRAM เข้า Compute Core) การลดขนาดบิต (เช่น จาก FP16 เป็น Q4_K_M) ช่วยลดปริมาณข้อมูลที่ต้องถ่ายโอนลงกว่า 3 เท่า ทำให้ความเร็ว Throughput เพิ่มขึ้นจาก ~18.5 เป็น **70.2 tokens/s (เร็วขึ้น 3.8 เท่า)** และลดเวลาเฉลี่ยจาก 22.81s เหลือ **6.04s**
  2. **VRAM Footprint:** ใช้ VRAM ลดลงจาก ~8.2 GB เหลือเพียง **~3.1 GB (ประหยัด 62%)** ทำให้การ์ดจอ Desktop (12 GB VRAM) สามารถรันโมเดลพร้อมรองรับ Context Window ขนาดใหญ่และหลาย Request พร้อมกันได้
- **สิ่งที่แลกไป (Trade-offs):**
  - **Quantization Error / Perplexity:** การบีบอัดตัวเลขทศนิยมเหลือ 4 บิต (เฉลี่ย 4.99 Bits Per Weight) ทำให้เกิด Quantization Loss เล็กน้อย ซึ่งในโมเดลภาษาทั่วไปอาจทำให้ Perplexity เพิ่มขึ้นเล็กน้อย
  - **ผลในทางปฏิบัติ (Domain Preservation):** จากการทดสอบเปรียบเทียบใน EXP-012 พบว่าในงานตอบคำถามภาษีที่ผ่าน Fine-tuning และมี Guardrail ควบคุม โมเดล Q4_K_M ยังคงรักษา **Citation Grounding Precision ได้ 100.0%** เท่ากับโมเดล FP16/Q8_0 โดยไม่มีการสูญเสียความแม่นยำด้านข้อกฎหมาย

### คำถามที่ 2: *ทำไม CI ควรมี Eval Gate แทนที่จะมีแค่ Unit Test ทั่วไป?*
- **ข้อจำกัดของ Unit Test ทั่วไป:**
  - Unit Test ตรวจสอบเฉพาะ Logic ระดับฟังก์ชันเดี่ยวๆ เช่น ตรวจว่าฟังก์ชันคืนค่าตาม Data Type ที่กำหนดหรือไม่ หรือโค้ดไม่พ่น Exception ออกมา
  - Unit Test ไม่สามารถตรวจจับ **Model Behavioral Regression** ได้ เช่น หากมีการแก้ไข System Prompt หรือ Chunks ข้อมูล อาจทำให้โมเดลเริ่มหลอนมาตรากฎหมาย (Hallucinations) หรือทำให้ Guardrail ผ่อนปรนจน Jailbreak ทะลุได้โดยที่ Unit Test ยังคงเป็นสีเขียว
- **บทบาทของ Eval Gate:**
  - Eval Gate ทำหน้าที่เป็น **Quality & Safety Circuit Breaker** ในระดับระบบ (System Performance)
  - กำหนดเกณฑ์แบบ **Zero-Tolerance** ในมิติที่ยอมรับความผิดพลาดไม่ได้ (เช่น การคำนวณภาษีผิด หรือการหลุดตอบคำถามเลี่ยงภาษี) หากคะแนนตกเกณฑ์ ระบบ CI จะสั่งปฏิเสธ (Fail Build / Block Merge) ทันที ทำให้ทีมมั่นใจได้ว่าโค้ดที่เข้าสู่ `main` มีความปลอดภัยและคงมาตรฐานเสมอ

---

## 4. บทเรียนสำคัญเชิงวิศวกรรม (Engineering Retrospective)

1. **สถาปัตยกรรม Windows vs Linux ใน Ollama:**
   - การรัน Ollama บน Windows จะใช้เอนจิน `llama-server.exe` (llama.cpp) ซึ่งรองรับเฉพาะไฟล์ `.gguf` เท่านั้น การชี้ Modelfile ไปยังโฟลเดอร์ safetensors ตรงๆ จะทำให้ระบบพยายามเรียก Apple MLX Runtime และเกิด Error ดังนั้นกระบวนการ Convert จึงต้องเป็น: LoRA Adapter -> Merge Weights -> GGUF F16 -> GGUF Quantization
2. **การปลดล็อก Over-defense Dilemma:**
   - ในสัปดาห์ที่ 12 พบว่า Guardrail เข้มงวดเกินไปจนตีกลับคำตอบที่ถูกต้องให้กลายเป็น Refusal การแก้ปัญหาด้วยการขยาย Regex ครอบคลุมสำนวนภาษาธรรมชาติ และการยกเว้นข้อบังคับ Citation เมื่อ Tool คำนวณสำเร็จ ทำให้ระบบมีความเป็นมิตรและตอบคำถามได้สมบูรณ์ขึ้นโดยยังคงความปลอดภัย
3. **การออกแบบ Docker สำหรับ AI Service:**
   - การแยก Serving Engine ออกไปรันภายนอก (หรือรันบน Host GPU) ทำให้ Image ของ FastAPI มีขนาดกะทัดรัด ($< 1.5\text{ GB}$) โดยการเลือกใช้ PyTorch CPU-only ใน Image แทนการนำ CUDA Toolchain ขนาด 8 GB เข้าไปในคอนเทนเนอร์ ช่วยให้การ Build บน CI รวดเร็วและประหยัดพื้นที่ดิสก์อย่างมหาศาล

---

## 5. แผนงานสัปดาห์ถัดไป (Week 14: Phase 5 Final Release)

- **Observability & Tracing:** ติดตั้ง OpenTelemetry / Tracing เพื่อมอนิเตอร์ Latency, Token Usage, และ Tool Calls
- **User Interface (UI):** พัฒนา Web UI แบบ Interactive สำหรับผู้ใช้งานทั่วไป พร้อมแสดงผล Citation และคำนวณภาษีแบบเรียลไทม์
- **Final Release & Documentation:** สรุปผลงานปิดโปรเจกต์ 14 สัปดาห์ และเตรียมการนำเสนอ
