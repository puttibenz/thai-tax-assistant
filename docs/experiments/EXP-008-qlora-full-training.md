# EXP-008: QLoRA Full Training Run (Qwen2.5-3B-Instruct)

- **วันที่:** 2026-10-13
- **สถานะ:** สำเร็จ (Passed - Issue #3)
- **โมเดลฐาน:** `Qwen/Qwen2.5-3B-Instruct` (Quantized 4-bit NF4)
- **ชุดข้อมูลฝึกฝน (Train):** `data/processed/synthetic_train.jsonl` (100 ตัวอย่าง)
- **ชุดข้อมูลประเมิน (Val):** `data/processed/synthetic_val.jsonl` (18 ตัวอย่าง)
- **ฮาร์ดแวร์:** NVIDIA GeForce RTX 3060 12GB (Windows Native)
- **สคริปต์รัน:** `scripts/train_qlora.py`
- **เอาต์พุต (Artifacts):** `models/qwen2.5-3b-thaitax-adapter/` (`adapter_model.safetensors` ขนาด 59.9 MB)

---

## 1. วัตถุประสงค์ (Objective)
ดำเนินการ Fine-tune โมเดลภาษา `Qwen/Qwen2.5-3B-Instruct` ด้วยเทคนิค QLoRA (4-bit NF4 + LoRA Adapters) บนชุดข้อมูลคู่คำถาม-คำตอบภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568 ชุดเต็ม (100 ข้อฝึกฝน / 18 ข้อประเมินผล) เพื่อ:
1. ปรับพฤติกรรมโมเดลให้อ้างอิงโครงสร้างคำตอบภาษีและการระบุเงื่อนไข/ข้อยกเว้นตามแนวทางภาษีไทย
2. ตรวจสอบการลดลงของ Training Loss และ Validation Loss ตลอด 3 Epochs
3. ยืนยันว่าโมเดลมีความสามารถในการสรุปความรู้ (Generalization) และไม่เกิดภาวะ Overfitting บนชุดข้อมูลประเมิน

---

## 2. พารามิเตอร์และการตั้งค่า (Hyperparameters & Configuration)

- **Quantization:** 4-bit NormalFloat (NF4), Double Quantization, Compute Dtype: `bfloat16`
- **LoRA Configuration:**
  - Rank ($r$): `16`
  - Alpha ($\alpha$): `32` (Scaling factor = 2.0)
  - Dropout: `0.05`
  - Target Modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (All 7 linear projection layers)
- **Batch Size & Optimization:**
  - Per-device train batch size: `1`
  - Gradient accumulation steps: `8` (Effective Batch Size = 8)
  - Optimizer: `paged_adamw_8bit`
  - Learning Rate: `2e-4`
  - LR Scheduler: `cosine` (Warmup ~5%)
  - Weight Decay: `0.0`
- **Memory & Sequence Controls:**
  - Max Sequence Length: `1,536` tokens
  - Gradient Checkpointing: `True`
  - Cache Emptying: `torch_empty_cache_steps=1`
  - CUDA Allocator: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- **Training Strategy:**
  - Epochs: `3` (รวมทั้งหมด 39 Optimizer steps)
  - Evaluation Strategy: ประเมินทุกๆ 10 steps
  - Checkpoint Save Strategy: บันทึกทุกๆ 20 steps (`checkpoint-20`, `checkpoint-39`)

---

## 3. ผลการทดสอบและตัวชี้วัด (Scorecard & Loss Progression)

### สรุปตัวชี้วัดหลัก (Scorecard)

| เมตริก (Metric) | ผลลัพธ์ (Measured) | การประเมิน |
| :--- | :---: | :--- |
| **Initial Train Loss (Step 1)** | **1.4277** | จุดเริ่มต้นก่อนการปรับน้ำหนัก |
| **Final Train Loss (Step 39)** | **0.2959** | ลดลงอย่างมีนัยสำคัญ (~79.3%) |
| **Initial Val Loss (Step 10)** | **0.6894** | สะท้อนความเข้าใจชุดทดสอบหลัง Epoch 1 |
| **Final Val Loss (Step 39)** | **0.4390** | **ต่ำสุดตลอดการรัน (ไม่เกิด Overfit)** |
| **Training Runtime** | **~12 นาที (720 วินาที)** | เฉลี่ย ~18.5 วินาที/step รวม Validation |
| **Peak VRAM Usage** | **~8.2 GB / 12 GB** | ปลอดภัย ไม่เกิด OOM บน Windows |
| **Adapter Model Size** | **59.9 MB** | กะทัดรัด พร้อมสำหรับการนำไป Inference |

---

### พัฒนาการของ Loss (Loss Trajectory)

| Step | Epoch | Train Loss | Validation Loss (18 ตัวอย่าง) | Gradient Norm | Learning Rate |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.08 | 1.4277 | - | 1.3672 | 0.00e-00 |
| 5 | 0.40 | 1.1904 | - | 0.4434 | 1.99e-04 |
| 10 | 0.81 | 0.8226 | **0.6894** | 0.4922 | 1.83e-04 |
| 15 | 1.16 | 0.5467 | - | 0.3730 | 1.52e-04 |
| 20 | 1.57 | 0.5276 | **0.4817** | 0.3438 | 1.13e-04 |
| 25 | 1.97 | 0.4849 | - | 0.2734 | 7.07e-05 |
| 30 | 2.32 | 0.5252 | **0.4440** | 0.2578 | 3.39e-05 |
| 35 | 2.73 | 0.4502 | - | 0.2656 | 8.88e-06 |
| 38 | 2.97 | 0.3072 | - | 0.2734 | 1.44e-06 |
| **39** | **3.00** | **0.2959** | **0.4390** | **0.4473** | **3.60e-07** |

---

## 4. ปัญหาที่พบและการแก้ไขเชิงวิศวกรรม (Engineering Notes)

1. **CUDA Out of Memory (OOM) ใน Cross-Entropy Loss:**
   - *ปัญหา:* เมื่อเริ่มรันชุดเต็มด้วย `batch_size = 2` และ `max_length = 2048` เกิด `torch.OutOfMemoryError` ระหว่างการเรียก `cross_entropy_loss` เนื่องจาก Vocab size ขนาดใหญ่ของ Qwen2.5 (151,936 คำ) ทำให้ Logits Tensor มีขนาดใหญ่มาก PyTorch พยายามจองหน่วยความจำ 9.27 GiB ในครั้งเดียวจน VRAM 12GB เต็ม
   - *การแก้ไข:*
     1. ปรับ `batch-size` เหลือ `1` และเพิ่ม `grad-accum` เป็น `8` เพื่อรักษา Effective Batch Size = 8
     2. ลด `max_seq_len` เหลือ `1,536` tokens เพื่อลดขนาดบัฟเฟอร์ Logits ลงเหลือ ~2.5 GiB
     3. ตั้งค่า `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` เพื่อลดปัญหา Memory Fragmentation
     4. เพิ่ม `torch_empty_cache_steps=1` ใน `SFTConfig`
   - *ผลลัพธ์:* การเทรนทำงานราบรื่นและใช้ VRAM ไม่เกิน ~8.2 GB

2. **การคงสภาพ Generalization:**
   - ผลการรัน 3 Epochs แสดงให้เห็นว่า Validation Loss ลดลงต่อเนื่องทุกจุดประเมิน (`0.6894` -> `0.4817` -> `0.4440` -> `0.4390`) โดยไม่มีสัญญาณของ Loss U-turn ซึ่งยืนยันว่าการใช้ LoRA Dropout `0.05` ร่วมกับจำนวนข้อมูล 100 ข้อมีความสมดุลที่ดี

---

## 5. สรุปผลและก้าวถัดไป (Conclusion & Next Steps)

- **สรุปภาพรวม:** การ Fine-tune QLoRA ผ่านเกณฑ์ของ Issue #3 สำเร็จครบถ้วน 100% พร้อมได้โมเดล LoRA Adapter ที่สมบูรณ์
- **ก้าวถัดไป (Issue #4):**
  1. พัฒนาสคริปต์สำหรับการทำ Inference และ Evaluation (`scripts/evaluate_qlora.py`)
  2. โหลด Base Model (`Qwen/Qwen2.5-3B-Instruct`) เปรียบเทียบกับ Base + Adapter บนชุดทดสอบ
  3. วัดผลเชิงคุณภาพ (Format adherence, Citations) และเชิงปริมาณเพื่อประเมินความพร้อมก่อนรวมเข้าสู่ RAG Pipeline (Week 10)
