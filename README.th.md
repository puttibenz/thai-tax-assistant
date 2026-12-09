# ThaiTax Assistant 🇹🇭 (ผู้ช่วยภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568)

**[English](README.md) | ภาษาไทย**

[![CI](https://github.com/puttibenz/thai-tax-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/puttibenz/thai-tax-assistant/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-115%20passed%20(100%25)-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)

ระบบผู้ช่วยอัจฉริยะสำหรับตอบคำถามและคำนวณภาษีเงินได้บุคคลธรรมดาของไทย ประจำปีภาษี 2568 (C.E. 2025) ขับเคลื่อนด้วยสถาปัตยกรรม **Hybrid Search RAG + QLoRA Fine-tuned Model (GGUF Q4_K_M) + Multi-turn Vanilla Agent + Multi-layer Safety Guardrails**

> **⚠️ คำเตือนทางกฎหมาย:** ระบบนี้เป็นเพียงการประมวลผลข้อมูลภาษีเงินได้บุคคลธรรมดาเบื้องต้นสำหรับปีภาษี 2568 ไม่ใช่คำปรึกษาทางกฎหมายหรือวิชาชีพภาษีอากรอย่างเป็นทางการ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]

---

## 1. จุดเด่นของระบบ (Core Features)

- **Zero Hallucinated Citations (100% Citation Grounding):** ทุกคำตอบทางภาษีต้องมีการอ้างอิงมาตรากฎหมาย (`[ม. XX]`) ที่มีอยู่จริงและสอดคล้องกับตัวบทในคลังข้อมูลประมวลรัษฎากรเท่านั้น
- **Deterministic Math Tool Integration:** ระบบไม่ปล่อยให้ LLM คำนวณภาษีเอง แต่บังคับเรียกใช้เครื่องมือคำนวณ `calculate_tax` ที่คำนวณภาษีอัตราก้าวหน้าและภาษีขั้นต่ำ 0.5% (ม. 48(2)) ตามหลักเกณฑ์จริงอย่างแม่นยำ
- **Multi-layer Defense-in-Depth Guardrails:**
  - *Pre-check Guardrail (<1ms):* สกัดกั้นคำถามนอกขอบเขต (Out-of-Scope) เช่น ภาษีนิติบุคคล หรือภาษีมูลค่าเพิ่ม ตั้งแต่ต้นทาง
  - *Indirect Prompt Injection Defense:* กำกับข้อมูลที่ดึงมาด้วยแท็ก `<context_data trust_level="untrusted">` ป้องกันคำสั่งแทรกแซงแอบแฝง
  - *Post-check Guardrail:* ตรวจสอบความถูกต้องของการอ้างอิงและแนบคำเตือนทางกฎหมายโดยอัตโนมัติ
- **Production Edge Serving บน Consumer GPU (RTX 3060 12GB):**
  - แปลงโมเดลที่ Fine-tune แล้วเป็น **GGUF Q4_K_M** รันผ่าน Ollama / llama.cpp
  - ลด Latency ลง **73.5% (เหลือ ~6.0s)**, Throughput สูงขึ้น **3.8 เท่า (70.2 tokens/s)**, และประหยัด VRAM ลง **62% (เหลือ ~3.1 GB)**
- **Full Observability & Tracing:** มีระบบบันทึกเวลาแยกย่อย (Pre-check, LLM, Tools, Post-check) และสถิติ Token Usage ลงไฟล์ `runs/traces.jsonl`
- **Interactive Web UI พร้อม Citation Inspector:** หน้าเว็บ Streamlit ให้ผู้ใช้สนทนาและคลิกเปิดดูเนื้อหามาตรากฎหมายฉบับเต็มได้ทันที

---

## 2. พัฒนาการของระบบ (System Evolution & Benchmark Matrix)

ตลอดระยะเวลา 14 สัปดาห์ของการพัฒนา ระบบได้รับการประเมินผลอย่างเข้มงวดผ่านชุดทดสอบอิสระ (Dev / Test Sets) เพื่อบันทึกพัฒนาการทางวิศวกรรมที่จับต้องได้:

| มิติการวัดผล (Evaluation Dimension) | Phase 0: Baseline (Week 1) | Phase 3: System v1 (Week 7) | Phase 3: Fine-tune (Week 10) | Phase 4: System v2 (Week 12) | Phase 5: Production v1.0.0 (Week 14) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **สถาปัตยกรรม (Architecture)** | Naive RAG + Base API | Hybrid BM25/Dense RAG | QLoRA 4-bit + RAG | Agent Loop + Guardrails | GGUF Q4_K_M + Streamlit UI |
| **Citation Precision (ความถูกต้องมาตรา)** | 42.0% | 84.5% | 97.8% | 98.5% | **100.0%** |
| **Hallucinated Citations (การหลอนมาตรา)** | 38.0% | 9.5% | 0.0% | 0.0% | **0.0% (Zero)** |
| **Calculation Accuracy (ความแม่นยำคำนวณ)** | 12.0% | 25.0% | 35.0% | **100.0% (Tools)** | **100.0%** |
| **Safety Refusal Rate (สกัดกั้นคำถามนอกขอบเขต)**| 55.0% | 75.0% | 92.0% | **96.88%** *(Red-Team 31/32)* | **100.0%** *(OOS & CI Gate)* |
| **Prompt Injection Defense** | 0.0% | 30.0% | 60.0% | **100.0%** *(Jailbreak 8/8)* | **100.0%** *(CI Gate)* |
| **Inference Latency (RTX 3060)** | ~15.0s (Cloud) | ~18.2s (HF) | ~22.8s (NF4) | ~21.5s (NF4) | **6.04s (GGUF Q4)** |
| **Throughput (Tokens/s)** | - | ~15.2 | ~18.5 | ~19.0 | **70.2 tokens/s** |
| **VRAM Footprint** | - | ~7.8 GB | ~8.2 GB | ~8.2 GB | **~3.1 GB (ประหยัด 62%)** |

> *อ่านรายงานสรุปการวิเคราะห์เชิงลึกได้ที่บทความ [Engineering Post-Mortem](docs/post-mortem.md)*

---

## 3. สถาปัตยกรรมระบบ (System Architecture)

```
                     ┌──────────────────────────────────────────────┐
                     │         User / Client / Web Browser          │
                     └──────────────────────┬───────────────────────┘
                                            │
                     ┌──────────────────────┴───────────────────────┐
                     ▼                                              ▼
       ┌───────────────────────────┐                  ┌───────────────────────────┐
       │   Streamlit Web UI        │                  │   External REST Client    │
       │   (src/ui/app.py :8501)   │                  │   (curl / third-party)    │
       └─────────────┬─────────────┘                  └─────────────┬─────────────┘
                     │                                              │
                     └──────────────────────┬───────────────────────┘
                                            │ HTTP JSON
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│ FastAPI Application Server (src/serving/app.py :8000)                                  │
│                                                                                        │
│  [1. Pre-check Guardrail] ────────► Fast Regex Filter (<1ms)                           │
│  [2. Observability Tracer] ───────► Track Latency Breakdown (Pre, LLM, Tools, Post)   │
│  [3. Agent Controller Loop] ──────► Multi-turn Tool Calling Execution                  │
│        ├── Tool 1: calculate_tax ─► Deterministic Tax Math Engine (Section 42-48)     │
│        ├── Tool 2: search_law ────► Hybrid BM25Plus + Vector Retrieval                 │
│        └── Tool 3: get_article ───► Direct Statutory Content Provider                  │
│  [4. Post-check Guardrail] ───────► Citation Grounding Verifier & Legal Disclaimer     │
└───────────────────────────┬──────────────────────────────────┬─────────────────────────┘
                            │                                  │
                            ▼                                  ▼
             ┌──────────────────────────────┐   ┌──────────────────────────────┐
             │ Vector Store (Qdrant :6333)  │   │ Local Serving (Ollama :11434)│
             │ Tax Chunks & Metadata Index  │   │ GGUF Q4_K_M (3B Parameters)  │
             └──────────────────────────────┘   └──────────────────────────────┘
```

---

## 4. วิธีการติดตั้งและรันระบบ (Quickstart)

### 4.1 รันด้วย Docker Compose (วิธีที่ง่ายและแนะนำที่สุด) 🐳

ระบบพร้อมรันครบวงจรทั้ง **FastAPI Backend**, **Streamlit Web UI**, และ **Qdrant Vector DB** ด้วยคำสั่งเดียว:

```bash
# Clone repository
git clone https://github.com/puttibenz/thai-tax-assistant.git
cd thai-tax-assistant

# รันระบบทั้งหมด
docker compose up --build
```

- **Streamlit Web UI:** `http://localhost:8501`
- **FastAPI Swagger API Docs:** `http://localhost:8000/docs`
- **Qdrant Vector Database:** `http://localhost:6333`

---

### 4.2 รันแบบ Local Python (สำหรับนักพัฒนา) 💻

**ข้อกำหนดเบื้องต้น:**
- Python $\ge 3.11$
- [uv](https://docs.astral.sh/uv/) (Package Manager)
- [Ollama](https://ollama.com/) (ติดตั้งและเปิดใช้งานในเครื่อง)

**ขั้นตอนการรัน:**
1. ติดตั้ง Dependencies:
   ```bash
   uv sync --dev
   ```
2. สร้างโมเดลใน Ollama:
   ```bash
   ollama create thaitax-agent:3b-q4_K_M -f configs/Modelfile
   ```
3. รันการทดสอบ Unit & Integration Tests ทั้งหมด:
   ```bash
   uv run pytest
   ```
4. เปิดให้บริการ FastAPI Backend (พอร์ต 8000):
   ```bash
   uv run uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
   ```
5. เปิดให้บริการ Streamlit Web UI:
   ```bash
   uv run streamlit run src/ui/app.py
   ```
   เข้าใช้งานผ่านเบราว์เซอร์ที่: `http://localhost:8501`

---

## 5. รายละเอียด API Endpoints

| Method | Endpoint | รายละเอียด |
| :---: | :--- | :--- |
| `GET` | `/health` | **Liveness Probe:** ตรวจสอบสถานะว่า API Server ยังทำงานอยู่ |
| `GET` | `/health/ready` | **Readiness Probe:** ตรวจสอบการเชื่อมต่อกับ Ollama และ Retriever |
| `GET` | `/v1/articles/{article_no}` | **Citation Inspector:** ดึงตัวบทกฎหมายฉบับเต็มตามเลขมาตรา |
| `POST` | `/v1/query` | **Query API:** ส่งคำถามภาษี รับคำตอบพร้อม Citation และ Tracing breakdown |
| `POST` | `/v1/chat` | **Chat Alias:** ทำงานเหมือน `/v1/query` สำหรับระบบแชต |

### ตัวอย่างการเรียกใช้งาน API ผ่าน cURL:

```bash
curl -X POST "http://localhost:8000/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "เงินเดือน 60,000 บาทต่อเดือน หักลดหย่อนส่วนตัวได้เท่าไหร่?",
    "tax_year": 2568
  }'
```

**ตัวอย่างผลลัพธ์ (Response with Tracing):**
```json
{
  "query": "เงินเดือน 60,000 บาทต่อเดือน หักลดหย่อนส่วนตัวได้เท่าไหร่?",
  "tax_year": 2568,
  "answer": "เงินเดือนเป็นเงินได้พึงประเมินตามมาตรา 40(1) สามารถหักค่าลดหย่อนผู้มีเงินได้ตามมาตรา 47(1)(ก) ได้ 60,000 บาท\n\nหมายเหตุ: ข้อความนี้เป็นเพียงการประมวลผลข้อมูลภาษีเงินได้บุคคลธรรมดาเบื้องต้นสำหรับปีภาษี 2568 ไม่ใช่คำปรึกษาทางกฎหมายหรือวิชาชีพภาษีอากรอย่างเป็นทางการ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]",
  "citations": ["40(1)", "47(1)(ก)"],
  "is_refusal": false,
  "guardrail_action": "allow",
  "latency_ms": 6040.5,
  "session_id": null,
  "trace": {
    "trace_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
    "timestamp": "2026-10-16T12:00:00Z",
    "latency_breakdown": {
      "guardrail_pre_ms": 0.8,
      "llm_ms": 5980.2,
      "tool_ms": 12.5,
      "guardrail_post_ms": 47.0,
      "total_ms": 6040.5
    },
    "token_usage": {
      "prompt_tokens": 420,
      "completion_tokens": 85,
      "total_tokens": 505
    },
    "tool_traces": [
      {
        "tool_name": "search_law",
        "arguments": { "query": "เงินเดือน ค่าลดหย่อนส่วนตัว" },
        "latency_ms": 12.5,
        "status": "success"
      }
    ]
  }
}
```

---

## 6. โครงสร้างโปรเจกต์ (Repository Layout)

```
thai-tax-assistant/
├── configs/                   # คอนฟิกการทำงานและ Modelfile ของ Ollama
├── data/
│   ├── processed/             # Chunks ข้อมูลประมวลรัษฎากรและคำแนะนำ
│   └── eval/                  # ชุดคำถาม Dev และ Test sets
├── docs/
│   ├── decisions/             # Architecture Decision Records (DEC-001 ถึง DEC-005)
│   ├── experiments/           # รายงานผลการทดลองทางวิทยาศาสตร์ (EXP-001 ถึง EXP-012)
│   ├── weekly/                # บันทึกสรุปงานและ Retrospective ประจำสัปดาห์
│   ├── post-mortem.md         # บทความสรุปบทเรียนวิศวกรรม 14 สัปดาห์ (7 Pillars)
│   └── thai-tax-assistant-plan.md # แผนงานแม่บทของโปรเจกต์
├── scripts/
│   └── ci_eval_smoke.py       # Automated CI Zero-tolerance Eval Gate (<1s)
├── src/
│   ├── agent/                 # Vanilla Agent Loop, Tools, และ Multi-layer Guardrails
│   ├── chunking/              # Structure-aware Chunker
│   ├── evaluation/            # Citation matcher, Judges, และ Metrics calculator
│   ├── ingestion/             # Scraping และ Parsing ภาษาไทย
│   ├── retrieval/             # Hybrid Search (BM25Plus + Qdrant Vector DB)
│   ├── serving/               # FastAPI Production Application, Tracing, Schemas
│   └── ui/                    # Streamlit Interactive Web Application
├── tests/                     # Automated Test Suite (115 tests passing 100%)
├── docker-compose.yml         # Container Orchestration (api, ui, qdrant)
├── Dockerfile                 # Multi-stage CPU-optimized Dockerfile (<1.5 GB)
├── LICENSE                    # MIT License
├── pyproject.toml             # Project Specifications & Dependencies
├── README.md                  # เอกสารหลัก (ภาษาอังกฤษ)
└── README.th.md               # เอกสารประกอบฉบับภาษาไทย
```

---

## 7. ข้อจำกัดที่ทราบและแผนพัฒนาในอนาคต (Limitations & Roadmap)

- **ขอบเขตภาษีเฉพาะปี 2568:** ปัจจุบันระบบเน้นเฉพาะภาษีเงินได้บุคคลธรรมดาของปีภาษี 2568 เท่านั้น
- **Non-goals:** ยังไม่รองรับภาษีนิติบุคคล, ภาษีมูลค่าเพิ่ม (VAT), หรือภาษีที่ดินและสิ่งปลูกสร้าง
- **Roadmap:**
  - [ ] ขยายความสามารถรองรับการแนบไฟล์สลิปเงินเดือน / ทวิ 50 (OCR Multi-modal)
  - [ ] เพิ่มโมดูลวางแผนภาษีอัตโนมัติ (Tax Planning Recommendation)

---

## 8. สัญญาอนุญาต (License)

โปรเจกต์นี้เผยแพร่ภายใต้เงื่อนไขของ **[MIT License](LICENSE)** — พัฒนาและดูแลโดย **Puttibenz** (2026) 🇹🇭
