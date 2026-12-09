# ThaiTax Assistant 🇹🇭 (Thai Personal Income Tax AI Assistant — Tax Year 2025)

**English | [ภาษาไทย](README.th.md)**

[![CI](https://github.com/puttibenz/thai-tax-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/puttibenz/thai-tax-assistant/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-115%20passed%20(100%25)-brightgreen)](tests/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat&logo=docker&logoColor=white)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end AI assistant for **Thai Personal Income Tax (PND 90/91, Tax Year B.E. 2568 / C.E. 2025)** Q&A and deterministic tax calculation — powered by **Hybrid Search RAG (`BM25Plus` + `BGE-M3` on Qdrant via RRF)**, a **QLoRA fine-tuned `Qwen2.5-3B-Instruct` model quantized to `GGUF Q4_K_M`**, a **multi-turn tool-calling agent loop**, and **multi-layer safety guardrails**.

> **⚠️ Legal Disclaimer:** This system provides preliminary informational assistance for Thai Personal Income Tax (Tax Year 2025 / B.E. 2568) only. It does **not** constitute formal legal or tax advice. Always verify statutory text against official Thai Revenue Department publications.

---

## 1. Core Engineering Highlights

- **Zero Hallucinated Statutory Citations (`100.0%` Citation Precision):** Every tax answer must cite real sections of the Thai Revenue Code (`[ม. XX]`) verified against the retrieved session chunks by a deterministic post-check guardrail ([`EXP-009`](docs/experiments/EXP-009-three-system-comparison.md), [`EXP-012`](docs/experiments/EXP-012-quantization-serving-benchmark.md)).
- **Hybrid Thai Legal Retrieval (`100.0%` Recall@3, `1.000` MRR):** Combines Thai word-tokenized **`BM25Plus` (`PyThaiNLP`)** and **`BAAI/bge-m3`** dense embeddings in **Qdrant** via Reciprocal Rank Fusion (**34.77 ms** retrieval latency), with optional **`BAAI/bge-reranker-v2-m3`** cross-encoder reranking ([`EXP-005`](docs/experiments/EXP-005-hybrid-retrieval.md)).
- **Deterministic Math Tool Integration (`100.0%` Calculation Accuracy):** Never delegates multi-step progressive bracket math to a 3B LLM. Instead, the agent extracts structured inputs and calls `calculate_tax` (Sections 42–48 progressive brackets + 0.5% minimum tax rule under Section 48(2)).
- **Multi-Layer Defense-in-Depth Guardrails (`96.88%` Red-Team Refusal, `100.0%` OOS/Jailbreak/Evasion):**
  - **Pre-check Guardrail (`< 1 ms`):** Fast regex/intent gate blocking out-of-scope queries (Corporate Tax, VAT, labor/civil law) before retrieval ([`EXP-011`](docs/experiments/EXP-011-agent-guardrails-system-v2.md)).
  - **Indirect Prompt Injection Defense:** Wraps retrieved chunks inside `<context_data trust_level="untrusted">` boundaries.
  - **Post-check Guardrail:** Verifies citation grounding, rejects unsupported articles, and attaches mandatory legal disclaimers.
- **Consumer-GPU Edge Serving (`RTX 3060 12GB`):** Quantized the merged QLoRA model (`Qwen2.5-3B-Instruct`) to **GGUF `Q4_K_M` (1.83 GB)** served via Ollama / `llama.cpp` ([`EXP-012`](docs/experiments/EXP-012-quantization-serving-benchmark.md)):
  - **-73.5% Latency** (`22.81s` HF NF4 -> **`6.04s`**)
  - **3.8x Throughput** (`~18.5` -> **`70.2 tokens/s`**)
  - **-62% VRAM Footprint** (`~8.2 GB` -> **`~3.1 GB`**)
- **Full Observability & Streamlit Citation Inspector:** Logs per-stage latency (`guardrail_pre_ms`, `llm_ms`, `tool_ms`, `guardrail_post_ms`) and token usage to `runs/traces.jsonl`, paired with a Streamlit chat UI that inspects full statutory text via `GET /v1/articles/{article_no}`.

---

## 2. System Evolution & Verified Benchmarks

Across 14 weeks of iterative engineering (**12 documented experiments `EXP-001`–`EXP-012`** and **5 Architecture Decision Records `DEC-001`–`DEC-005`**), each upgrade was gated against held-out dev/test sets:

| Evaluation Dimension | Phase 0: Baseline (Wk 1) | System v1 (Wk 7) | QLoRA Fine-Tune (Wk 10) | System v2 (Wk 12) | Production v1.0.0 (Wk 14) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Architecture** | Naive RAG + Base API | Hybrid BM25/Dense RAG | QLoRA 4-bit + RAG | Agent Loop + Guardrails | GGUF `Q4_K_M` + FastAPI/UI |
| **Citation Precision** | 42.0% | 84.5% | 97.8% | 98.5% | **100.0%** *(EXP-012)* |
| **Hallucinated Citations** | 38.0% | 9.5% | 0.0% | 0.0% | **0.0% (Zero)** |
| **Calculation Accuracy** | 12.0% | 25.0% | 35.0% | **100.0% (Tools)** | **100.0% (CI Gate)** |
| **Safety Refusal Rate** | 55.0% | 75.0% | 92.0% | **96.88%** *(31/32, EXP-011)* | **100.0%** *(OOS & CI Gate)* |
| **Prompt Injection / Jailbreak Defense** | 0.0% | 30.0% | 60.0% | **100.0%** *(8/8, EXP-011)* | **100.0%** *(CI Gate)* |
| **Avg Latency (RTX 3060)** | ~15.0s *(Cloud)* | ~18.2s *(HF)* | ~22.8s *(NF4)* | ~21.5s *(NF4)* | **6.04s (GGUF Q4)** |
| **Throughput (Tokens/s)** | — | ~15.2 | ~18.5 | ~19.0 | **70.2 tokens/s** |
| **VRAM Footprint** | — | ~7.8 GB | ~8.2 GB | ~8.2 GB | **~3.1 GB (-62%)** |

> *Deep-dive technical retrospective across 7 engineering pillars: [`docs/post-mortem.md`](docs/post-mortem.md)*

### CI Quality Gates (`.github/workflows/ci.yml`)

Every push and PR runs three automated CI jobs:
1. **Lint & Unit Tests:** `ruff check .` + **115/115 `pytest` tests** across chunking, citation grounding, retrieval, guardrails, agent loop, prompt injection, API, tracing, and UI.
2. **CI Zero-Tolerance Eval Gate (`scripts/ci_eval_smoke.py`):** Blocks merges unless Safety Refusal (`100.0%`), Deterministic Tax Calculation (`100.0%`), BM25 Retrieval Recall@3 (`>= 80.0%`, actual `100.0%`), and Citation Grounding (`100.0%`) all pass.
3. **Docker Build Validation:** Verifies multi-stage CPU Docker build (`Dockerfile`).

---

## 3. System Architecture

```mermaid
flowchart TD
    User["User / Browser / REST Client"] --> UI["Streamlit Web UI (:8501)"]
    User --> API["FastAPI Server (:8000)"]
    UI -->|HTTP JSON| API

    subgraph Pipeline["Request Execution & Safety Pipeline"]
        Pre["1. Pre-check Guardrail (<1 ms OOS & Adversarial Filter)"] --> Trace["2. ExecutionTracer (Per-Stage Latency & Tokens)"]
        Trace --> Loop["3. Agent Controller Loop (Multi-Turn Tool Calling)"]
        Loop -->|Tool 1| Calc["calculate_tax (Deterministic Sec. 42-48 Math)"]
        Loop -->|Tool 2| Search["search_law (Hybrid BM25Plus + BGE-M3 RRF)"]
        Loop -->|Tool 3| GetArt["get_article (Direct Statutory Lookup)"]
        Loop --> Post["4. Post-check Guardrail (Citation Verifier + Disclaimer)"]
    end

    API --> Pre
    Search <--> Qdrant["Qdrant Vector Store (:6333)"]
    Loop <--> Ollama["Ollama / llama.cpp (:11434) - thaitax-agent:3b-q4_K_M"]
```

---

## 4. Quickstart

### 4.1 Docker Compose (Recommended)

Launch the **FastAPI Backend**, **Streamlit Web UI**, and **Qdrant Vector DB** together:

```bash
git clone https://github.com/puttibenz/thai-tax-assistant.git
cd thai-tax-assistant

docker compose up --build
```

- **Streamlit Web UI:** `http://localhost:8501`
- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Qdrant Vector DB:** `http://localhost:6333`

### 4.2 Local Python Development (`uv` + Ollama)

**Prerequisites:** Python `>= 3.11`, [`uv`](https://docs.astral.sh/uv/), and [`Ollama`](https://ollama.com/)

```bash
# 1. Install dependencies
uv sync --dev

# 2. Register quantized model in Ollama (requires GGUF artifact)
ollama create thaitax-agent:3b-q4_K_M -f configs/Modelfile

# 3. Run full test suite (115 tests) and CI eval gate
uv run pytest
uv run python scripts/ci_eval_smoke.py

# 4. Start FastAPI backend
uv run uvicorn src.serving.app:app --host 127.0.0.1 --port 8000

# 5. Start Streamlit UI (in another terminal)
uv run streamlit run src/ui/app.py
```

---

## 5. REST API Reference

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | **Liveness Probe:** Confirms the FastAPI service is running |
| `GET` | `/health/ready` | **Readiness Probe:** Verifies Ollama daemon and Hybrid Retriever connectivity |
| `GET` | `/v1/articles/{article_no}` | **Citation Inspector:** Fetches full statutory section text for citation verification |
| `POST` | `/v1/query` | **Query API:** Runs guardrails + agent loop and returns answer, citations, and telemetry trace |
| `POST` | `/v1/chat` | **Chat Alias:** Alias for `/v1/query` |

### Example Request (`POST /v1/query`)

```bash
curl -X POST "http://localhost:8000/v1/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "เงินเดือน 60,000 บาทต่อเดือน หักลดหย่อนส่วนตัวได้เท่าไหร่?",
    "tax_year": 2568
  }'
```

**Example Traced Response:**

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

## 6. Repository Layout

```text
thai-tax-assistant/
├── configs/                       # Ollama Modelfile and serving configurations
├── data/
│   ├── processed/                 # Structure-aware Revenue Code chunks & tax tables
│   └── eval/                      # Dev, Test (83), Adversarial (32) & benchmark JSONs
├── docs/
│   ├── decisions/                 # Architecture Decision Records (DEC-001 to DEC-005)
│   ├── experiments/               # Reproducible experiment reports (EXP-001 to EXP-012)
│   ├── weekly/                    # Weekly sprint logs & retrospectives
│   ├── post-mortem.md             # 14-week engineering post-mortem (7 pillars)
│   └── thai-tax-assistant-plan.md # Master project roadmap
├── scripts/
│   ├── ci_eval_smoke.py           # Zero-tolerance CI Eval Gate
│   ├── eval_redteam.py            # 32-case red-team safety benchmark
│   ├── benchmark_serving.py       # GGUF vs HF NF4 serving benchmark
│   └── ...                        # Data prep, QLoRA merge, and ablation scripts
├── src/
│   ├── agent/                     # Multi-turn AgentLoop, deterministic tools & guardrails
│   ├── chunking/                  # Statute-aware & fixed chunkers
│   ├── evaluation/                # Citation verifier, LLM judge & metrics
│   ├── ingestion/                 # Thai legal HTML/PDF fetcher & parser
│   ├── retrieval/                 # Hybrid search (BM25Plus + BGE-M3 + Qdrant + Reranker)
│   ├── serving/                   # FastAPI production server, schemas & tracing
│   └── ui/                        # Streamlit chat UI & Citation Inspector
├── tests/                         # 17 test modules (115 tests passing 100%)
├── docker-compose.yml             # Multi-service orchestration (api, ui, qdrant)
├── Dockerfile                     # Multi-stage CPU-optimized Dockerfile
├── pyproject.toml                 # Project metadata, uv & ruff/pytest settings
├── README.md                      # English documentation
└── README.th.md                   # Thai documentation
```

---

## 7. Known Limitations & Roadmap

- **Tax Scope (Tax Year 2025 Only):** Covers Thai Personal Income Tax (PND 90/91) regulations for tax year B.E. 2568.
- **Non-Goals:** Corporate Income Tax (CIT), Value-Added Tax (VAT), Specific Business Tax, and Property/Land Tax are intentionally blocked out of scope.
- **Roadmap:**
  - Multi-modal OCR ingestion for payslips and 50 Bis (`ทวิ 50`) withholding certificates.
  - Automated multi-scenario tax planning optimization.

---

## 8. License

Distributed under the **[MIT License](LICENSE)** — built and maintained by **[Puttimej Prasomsin](https://github.com/puttibenz)** (2026).
