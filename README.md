# ThaiTax Assistant 🇹🇭 (ผู้ช่วยภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568)

ผู้ช่วยตอบคำถามและคำนวณภาษีเงินได้บุคคลธรรมดาประจำปีภาษี 2568 พร้อมระบบสกัดกั้นหลายชั้น (Defense-in-Depth Guardrails) และการอ้างอิงมาตรากฎหมายที่ตรวจสอบได้จริง 100% (Zero Hallucinated Citations)

> **คำเตือนทางกฎหมาย:** ระบบนี้เป็นเพียงการประมวลผลข้อมูลภาษีเงินได้บุคคลธรรมดาเบื้องต้นสำหรับปีภาษี 2568 ไม่ใช่คำปรึกษาทางกฎหมายหรือวิชาชีพภาษีอากรอย่างเป็นทางการ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]

---

## 1. สถาปัตยกรรมระบบ (System Architecture)

```
[ Client / Web UI / curl ]
           │
           ▼ HTTP (Port 8000)
┌─────────────────────────────────────────────────────────────┐
│ FastAPI Service (src/serving/)                              │
│                                                             │
│   1. Pre-check Guardrail (<1ms Offline Regex)               │
│   2. Agent Controller Loop (Multi-turn Tool Calling)        │
│        ├── Tool 1: calculate_tax (Deterministic Calculator) │
│        ├── Tool 2: search_law (BM25 + Vector Retrieval)     │
│        └── Tool 3: get_article (Full Law Articles)          │
│   3. Post-check Guardrail (Citation Grounding & Disclaimer) │
└──────────────────────┬──────────────────────────────────────┘
                       │
         ┌─────────────┴─────────────┐
         ▼                           ▼
┌──────────────────┐       ┌──────────────────┐
│ Vector Database  │       │ Serving Engine   │
│ (Qdrant :6333)   │       │ (Ollama :11434)  │
│ Tax Chunks Index │       │ GGUF Q4_K_M      │
└──────────────────┘       └──────────────────┘
```

---

## 2. วิธีการติดตั้งและรันระบบแบบ Local (Quickstart)

### ข้อกำหนดเบื้องต้น (Prerequisites)
- Python $\ge 3.11$
- [uv](https://docs.astral.sh/uv/) (Python Package Manager)
- [Ollama](https://ollama.com/) (สำหรับ Model Serving)

### ขั้นตอนการรัน
1. **Clone Repository & ติดตั้ง Dependencies:**
   ```bash
   git clone https://github.com/puttibenz/thai-tax-assistant.git
   cd thai-tax-assistant
   uv sync
   ```

2. **เตรียมโมเดลใน Ollama:**
   ```bash
   ollama create thaitax-agent:3b-q4_K_M -f configs/Modelfile
   ```

3. **รัน Automated Tests:**
   ```bash
   uv run pytest
   ```

4. **เปิดให้บริการ API Server:**
   ```bash
   uv run uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload
   ```
   เข้าดู Interactive Swagger API Docs ได้ที่: `http://localhost:8000/docs`

---

## 3. วิธีการรันระบบด้วย Docker & Docker Compose

ระบบรองรับการรันผ่าน Containerization ครบวงจรด้วยคำสั่งเดียว:

### 3.1 รัน API ร่วมกับ Host Ollama (แนะนำสำหรับ Desktop ที่มีการ์ดจอ)
เปิด Ollama บนเครื่องโฮสต์ จากนั้นสั่งรัน Container:
```bash
docker compose up --build
```
ระบบจะเปิดบริการ:
- **FastAPI Backend:** `http://localhost:8000` (เชื่อมต่อ Host GPU อัตโนมัติผ่าน `host.docker.internal:11434`)
- **Qdrant Vector Database:** `http://localhost:6333`

### 3.2 รันแบบ Standalone ใน Docker ทั้งหมด (สำหรับ Server / CI)
```bash
docker compose --profile full up --build
```

---

## 4. ตัวอย่างการเรียกใช้งาน API (API Usage Examples)

### ตรวจสอบสุขภาพระบบ (Health Check)
```bash
curl -X GET "http://localhost:8000/health"
```
**ผลลัพธ์:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2026-10-16T12:00:00Z",
  "checks": { "app": "ok" }
}
```

### สอบถามข้อมูลภาษี (Query Tax Advice)
```bash
curl -X POST "http://localhost:8000/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "เงินเดือน 60,000 บาทต่อเดือน หักลดหย่อนส่วนตัวได้เท่าไหร่?",
    "tax_year": 2568
  }'
```
**ผลลัพธ์:**
```json
{
  "query": "เงินเดือน 60,000 บาทต่อเดือน หักลดหย่อนส่วนตัวได้เท่าไหร่?",
  "tax_year": 2568,
  "answer": "เงินเดือนเป็นเงินได้พึงประเมินตามมาตรา 40(1) สามารถหักค่าลดหย่อนผู้มีเงินได้ตามมาตรา 47(1)(ก) ได้ 60,000 บาท\n\nหมายเหตุ: ข้อความนี้เป็นเพียงการประมวลผลข้อมูลภาษีเงินได้บุคคลธรรมดาเบื้องต้นสำหรับปีภาษี 2568 ไม่ใช่คำปรึกษาทางกฎหมายหรือวิชาชีพภาษีอากรอย่างเป็นทางการ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]",
  "citations": ["40(1)", "47(1)(ก)"],
  "is_refusal": false,
  "guardrail_action": "allow",
  "latency_ms": 5120.4,
  "session_id": null
}
```

---

## 5. การทดสอบและประเมินผล (Evaluation & Benchmarks)

- **Serving Latency & Quantization Benchmark:** อ่านสรุปผลที่ [`docs/experiments/EXP-012-quantization-serving-benchmark.md`](docs/experiments/EXP-012-quantization-serving-benchmark.md)
- **Safety Red-teaming & Guardrails Assessment:** อ่านสรุปผลที่ [`docs/experiments/EXP-011-agent-guardrails-system-v2.md`](docs/experiments/EXP-011-agent-guardrails-system-v2.md)
