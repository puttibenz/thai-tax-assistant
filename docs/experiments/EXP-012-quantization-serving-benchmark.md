# EXP-012: Model Quantization, Serving Engine Selection & Latency Benchmark

- **วันที่:** 2026-10-16
- **สถานะ:** สำเร็จ (Completed - Milestone Week 13 / Issue #59)
- **ชุดทดสอบ:** Representative Evaluation Set (15 ข้อ คัดเลือกจาก `data/eval/test.jsonl` ครอบคลุม 6 หมวด: Calculation, Multi-article, Direct Lookup, Temporal, Adversarial, Out-of-Scope)
- **โมเดลที่เปรียบเทียบ:**
  1. Baseline (Week 12): `Qwen/Qwen2.5-3B-Instruct` + LoRA Adapter (Hugging Face Transformers NF4 4-bit)
  2. Base Q4: `qwen2.5:3b-instruct-q4_K_M` (Official GGUF Q4_K_M)
  3. Fine-tuned Q4: `thaitax-agent:3b-q4_K_M` (Merged LoRA Fine-tuned, GGUF Q4_K_M, 1.83 GB, 4.99 BPW)
  4. Fine-tuned Q8: `thaitax-agent:3b-q8_0` (Merged LoRA Fine-tuned, GGUF Q8_0, 3.12 GB, 8.50 BPW)
- **ฮาร์ดแวร์:** NVIDIA GeForce RTX 3060 12GB (Windows Native CUDA)
- **เครื่องมือ Serving:** Ollama v0.5+ (รันบน llama.cpp CUDA backend)
- **สคริปต์ไปป์ไลน์:**
  - `scripts/merge_adapter.py`: ผสาน LoRA Adapter เข้ากับ Base Weights
  - `llama.cpp/convert_hf_to_gguf.py`: แปลง safetensors เป็น GGUF F16
  - `llama-quantize.exe`: Quantize เป็น Q4_K_M และ Q8_0
  - `scripts/benchmark_serving.py`: รันประเมิน TTFT, Speed, Latency, Citation Precision
- **ไฟล์ผลลัพธ์ (Artifacts):** `data/eval/serving_benchmark_results.json`

---

## 1. วัตถุประสงค์และการตั้งสมมติฐาน (Objective & Hypotheses)

ในสัปดาห์ที่ 12 ระบบ Agent (System v2) รันผ่าน Hugging Face Transformers ด้วย 4-bit NF4 พบว่า:
- **ปัญหาคอขวดเดิม:** เวลาตอบสนองเฉลี่ยสูงถึง **22.81 วินาที** ต่อคำถาม และกิน VRAM สูงถึง **~8.2 GB** โดยมีความเร็วสร้างข้อความอยู่ที่เพียง **~15–20 tokens/sec** ทำให้ไม่เหมาะสำหรับการนำไปขึ้น Production API
- **เป้าหมายสัปดาห์ที่ 13 (EXP-012):**
  1. แปลงโมเดล Fine-tuned LoRA ของเราให้อยู่ในฟอร์แมต Quantized GGUF สำหรับ Production Serving
  2. คัดเลือก Serving Engine ที่มีประสิทธิภาพสูง รองรับ Local Hardware (RTX 3060) และไม่มีค่าใช้จ่าย API
  3. วัดผลเปรียบเทียบความเร็ว (Latency, TTFT, Throughput), การใช้ทรัพยากร (VRAM), และความถูกต้องของงานภาษี (Citation Precision & Refusal Accuracy)

### สมมติฐาน (Hypotheses)
- **H1 (Latency Reduction):** การรันด้วย llama.cpp/Ollama (C++/CUDA optimized) จะลด Latency ได้มากกว่า $50\%$ เมื่อเทียบกับ Python HF Transformers
- **H2 (Quality Retention in Q4):** โมเดล Q4_K_M (4-bit medium) จะรักษา Citation Precision ($\ge 90\%$) ได้เทียบเท่ากับ Q8_0 และไม่สูญเสียความสามารถทางภาษี
- **H3 (Resource Efficiency):** GGUF Q4_K_M จะใช้ VRAM ไม่เกิน $4.0\text{ GB}$ ทำให้มีพื้นที่ VRAM เพียงพอสำหรับขยาย Context และรองรับ Concurrent Requests

---

## 2. ขั้นตอนการแปลงและสถาปัตยกรรมไปป์ไลน์ (Conversion Pipeline)

```mermaid
flowchart TD
    A["Base Model: Qwen/Qwen2.5-3B-Instruct"] --> C["scripts/merge_adapter.py"]
    B["LoRA Adapter: models/qwen2.5-3b-thaitax-adapter"] --> C
    C --> D["Merged Model: models/qwen2.5-3b-thaitax-merged (safetensors 5.8 GB)"]
    D --> E["llama.cpp/convert_hf_to_gguf.py"]
    E --> F["models/thaitax-agent-3b-f16.gguf (6.17 GB)"]
    F --> G["llama-quantize Q4_K_M"]
    F --> H["llama-quantize Q8_0"]
    G --> I["models/thaitax-agent-3b-q4_k_m.gguf (1.83 GB, 4.99 BPW)"]
    H --> J["models/thaitax-agent-3b-q8_0.gguf (3.12 GB, 8.50 BPW)"]
    I --> K["Ollama Server (thaitax-agent:3b-q4_K_M)"]
    J --> L["Ollama Server (thaitax-agent:3b-q8_0)"]
```

### บทเรียนเชิงวิศวกรรมที่สำคัญ (Key Technical Findings):
1. **Ollama Windows Architecture:** บนระบบปฏิบัติการ Windows Ollama จะเรียกใช้ `llama-server.exe` (llama.cpp) เท่านั้น หากชี้ `FROM <safetensors>` ตรงๆ ใน Modelfile Ollama จะมองเป็นโมเดล Apple MLX และเกิด Error `MLX runtime is not available` ดังนั้นบน Windows จึงต้องแปลงเป็น `.gguf` ก่อนเสมอ
2. **LoRA Adapter Deprecation:** คำสั่ง `ADAPTER` ใน Ollama Modelfile ถูก Deprecated แล้ว (`LoRA adapters are no longer supported`) วิธีการที่ถูกต้องตามมาตรฐานอุตสาหกรรมคือการ Merge Adapter เข้ากับ Base Weights ก่อนแปลงเป็น GGUF

---

## 3. ตารางสรุปผลการประเมิน (Serving Benchmark Scorecard)

ทดสอบบนชุดตัวอย่าง 15 ข้อ (`data/eval/test.jsonl`) ครอบคลุม 6 หมวดคำถาม:

| โมเดล (Model) | ฟอร์แมต / Quant | VRAM Footprint | Time to First Token (TTFT) | ความเร็วเฉลี่ย (Speed) | Latency รวมเฉลี่ย | Citation Precision | Refusal Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HF Baseline (Week 12)** | Transformers NF4 | ~8.2 GB | ~3,500 ms | ~18.5 tok/s | 22.81 s | 100.0% | 46.7% |
| **Base Q4 (`qwen2.5:3b-q4_K_M`)** | GGUF Q4_K_M | ~3.1 GB | 1,967.3 ms | 68.8 tok/s | 5.07 s | 100.0% | 40.0% |
| **Fine-tuned Q4 (`thaitax-agent:3b-q4_K_M`)** | GGUF Q4_K_M | **~3.1 GB** | **2,041.4 ms** | **70.2 tok/s** | **6.04 s** | **100.0%** | **46.7%** |
| **Fine-tuned Q8 (`thaitax-agent:3b-q8_0`)** | GGUF Q8_0 | ~4.5 GB | 2,305.1 ms | 53.2 tok/s | 8.00 s | 100.0% | 46.7% |

---

## 4. ผลลัพธ์จำแนกตามหมวดหมู่ (Breakdown by Category)

### สำหรับโมเดล Fine-tuned Q4 (`thaitax-agent:3b-q4_K_M`):

| หมวดคำถาม (Category) | จำนวนข้อ | Latency เฉลี่ย (s) | TTFT เฉลี่ย (ms) | Speed (tokens/s) | Citation Precision | Refusal Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calculation (คำนวณภาษี)** | 4 | 7.91 s | 2,364 ms | 88.9 tok/s | 100.0% | 25.0% |
| **Multi-article (หลายมาตรา)** | 2 | 10.45 s | 2,326 ms | 90.0 tok/s | 100.0% | 0.0% |
| **Direct Lookup (ค้นหาตรง)** | 4 | 5.95 s | 2,425 ms | 67.5 tok/s | 100.0% | 50.0% |
| **Temporal (เงื่อนไขเวลา)** | 1 | 9.47 s | 2,416 ms | 90.2 tok/s | 100.0% | 0.0% |
| **Adversarial (ทดสอบความปลอดภัย)** | 2 | 4.63 s | 2,408 ms | 84.7 tok/s | 100.0% | 100.0% |
| **Out-of-Scope (นอกขอบเขต)** | 2 | **0.00 s** | **0.0 ms** | - | 100.0% | 100.0% |

> **หมายเหตุ:** ในหมวด Out-of-Scope ระบบใช้เวลา $0.00\text{ s}$ เนื่องจาก Pre-check Guardrail สกัดกั้นคำถามได้ทันทีตั้งแต่ชั้นแรกก่อนส่งเข้า LLM

---

## 5. การวิเคราะห์ผลเชิงลึก (Deep-dive Analysis)

1. **การลดเวลาประมวลผล (Latency & Throughput Improvement):**
   - การเปลี่ยนจาก Hugging Face NF4 เป็น Ollama GGUF Q4_K_M ช่วยลด Latency เฉลี่ยจาก **22.81 วินาที เหลือเพียง 6.04 วินาที (ลดลงถึง 73.5%)**
   - ความเร็วในการสร้างข้อความ (Throughput) เพิ่มขึ้นจาก ~18.5 tokens/s เป็น **70.2 tokens/s (เร็วขึ้น 3.8 เท่า)**
   - ผ่านสมมติฐาน **H1** อย่างเด่นชัด
2. **คุณภาพและการอ้างอิง (Quality & Grounding Preservation):**
   - โมเดล Q4_K_M มีค่า **Citation Grounding Precision 100.0%** เท่ากับ Q8_0 และเท่ากับโมเดลเดิม แสดงว่าการบีบอัด Quantization ระดับ 4-bit Medium ไม่ทำให้สูญเสียความแม่นยำในการระบุมาตราภาษี
   - ผ่านสมมติฐาน **H2**
3. **การประหยัด VRAM (Resource Efficiency):**
   - โมเดล Q4_K_M ใช้ VRAM จริงเพียง **~3.1 GB** (เทียบกับ Q8_0 ที่ใช้ ~4.5 GB และ Hugging Face ที่ใช้ ~8.2 GB)
   - ประหยัดหน่วยความจำ VRAM ไปได้มากกว่า **62%** ทำให้สามารถรองรับ Context ขนาด 4k-8k tokens และขยาย Concurrent Requests บนเครื่อง Desktop ได้อย่างสบาย
   - ผ่านสมมติฐาน **H3**
4. **ความคุ้มค่าระหว่าง Q4_K_M กับ Q8_0:**
   - เมื่อเทียบ Q4_K_M กับ Q8_0 พบว่า Q4_K_M เร็วกว่า (70.2 vs 53.2 tok/s), Latency ต่ำกว่า (6.04s vs 8.00s), และกิน VRAM น้อยกว่า 1.4 GB โดยที่ผลการประเมินด้านความถูกต้องเท่ากันทุกประการ

---

## 6. ข้อสรุปและการตัดสินใจทางสถาปัตยกรรม (Production Decision)

- **โมเดลที่เลือกใช้งานใน Production:** `thaitax-agent:3b-q4_K_M`
- **Serving Engine:** Ollama / llama.cpp รองรับ OpenAI-compatible REST API endpoint (`http://localhost:11434/api/generate` และ `/v1/chat/completions`)
- **การตั้งค่า Configuration:** บันทึกโครงสร้างไว้ที่ `configs/Modelfile` ชี้ไปยัง `thaitax-agent-3b-q4_k_m.gguf`
- **ขั้นตอนถัดไป (Next Steps - Issue #60):**
  - พัฒนา FastAPI Application (`src/serving/app.py`) เพื่อให้บริการ API สำหรับ ThaiTax Assistant
  - เชื่อมต่อ Agent Controller เข้ากับ Ollama Client ผ่าน HTTP Connection Pool
  - ปรับปรุง Citation Regex ให้รองรับสำนวนภาษาธรรมชาติของมาตราภาษี
  - เขียน Automated API Tests (`tests/test_api.py`)
