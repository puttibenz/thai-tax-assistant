# EXP-007: QLoRA Overfit Sanity Check Test

- **วันที่:** 2026-10-13
- **สถานะ:** สำเร็จ (Passed - Issue #2)
- **โมเดลฐาน:** `Qwen/Qwen2.5-3B-Instruct` (Quantized 4-bit NF4)
- **ชุดทดสอบ:** 15 ตัวอย่างแรกจาก `data/processed/synthetic_train.jsonl`
- **ฮาร์ดแวร์:** NVIDIA GeForce RTX 3060 12GB (Windows Native)
- **สคริปต์รัน:** `scripts/train_qlora.py --sanity-check`

## 1. วัตถุประสงค์ (Objective)
พิสูจน์ว่า Pipeline การเทรน QLoRA สามารถเรียนรู้ (Learnability) และลดค่า Loss ได้จริง โดยการเทรนให้ Overfit บนข้อมูลขนาดเล็ก 15 ข้อ เป็นเวลา 15 Epochs ก่อนเริ่มเทรนชุดเต็ม เพื่อตรวจสอบ:
1. การโหลด Base Model แบบ 4-bit (NF4) บน VRAM 12GB
2. LoRA Adapter Configuration และ Gradient Flow ผ่าน Target Modules ทั้ง 7 โมดูล
3. เสถียรภาพของ Optimizer (Paged AdamW 8-bit) และ Gradient Checkpointing
4. ความเข้ากันได้ของระบบบน Windows Native (การรับมือกับข้อจำกัด Triton)

## 2. พารามิเตอร์การเทรน (Hyperparameters)
- **LoRA Config:** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `task_type="CAUSAL_LM"`
- **Target Modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Batch Size:** `per_device_train_batch_size=2`
- **Gradient Accumulation Steps:** `4`
- **Effective Batch Size:** 8
- **Learning Rate:** `2e-4` (Cosine Scheduler, `warmup_steps=0.05`)
- **Optimizer:** `paged_adamw_8bit`
- **Mixed Precision:** `bf16`
- **Epochs:** `15` (รวม 30 Steps)
- **Max Sequence Length:** `2048`

## 3. ผลการทดสอบ (Scorecard & Loss Progression)

| เมตริก (Metric) | ผลลัพธ์ (Measured) | การประเมิน |
| :--- | :---: | :--- |
| **Initial Loss (Step 1)** | **1.4945** | จุดเริ่มต้นโมเดล |
| **Final Loss (Step 30)** | **0.2544** | ลดลงอย่างมีนัยสำคัญ |
| **Minimum Loss** | **0.2306** (Step 26) | Overfit เข้าใกล้ 0 ตามเกณฑ์ |
| **Training Runtime** | **523.5 วินาที (~8.7 นาที)** | ความเร็วเฉลี่ย ~17.4 วินาที/step |
| **Throughput** | **~0.43 samples/second** | สม่ำเสมอ ไม่ติด I/O คอขวด |
| **Peak VRAM Usage** | **~8-9 GB / 12 GB** | ปลอดภัย ไม่เกิด OOM |
| **Artifact Output** | `runs/sanity_check_adapter/` | `adapter_model.safetensors` (59.9 MB) |

### รายละเอียดการลดลงของ Loss (Loss Trajectory)
- **Step 1:** `1.4945`
- **Step 5:** `1.1252`
- **Step 10:** `0.6811`
- **Step 15:** `0.4305`
- **Step 20:** `0.3236`
- **Step 25:** `0.2723`
- **Step 30:** `0.2544`

## 4. ปัญหาที่พบและวิธีแก้ไข (Troubleshooting & Engineering Notes)
1. **TRL 1.15.0 Triton Kernel Incompatibility บน Windows Native:**
   - *ปัญหา:* TRL 1.15.0 พยายามใช้ `fused_lm_head` (`_ChunkedLogProbFunction`) ซึ่งเป็น Triton kernel แต่บน Windows Native ไม่มี Triton ทำให้ตัวแปรกลายเป็น `None` ส่งผลให้เกิด `AttributeError: 'NoneType' object has no attribute 'apply'`
   - *วิธีแก้:* Monkey patch `add_fused_lm_head = lambda *args, **kwargs: None` และสร้างคลาส `WindowsSFTTrainer` ซับคลาสเพื่อเรียก `compute_loss` แบบมาตรฐานของ `transformers.Trainer`
2. **Dataset Column Collision:**
   - *ปัญหา:* การแปลง Chat template แล้วเก็บคอลัมน์ `messages` ไว้อาจทำให้ `SFTTrainer` สับสนระหว่างโหมด conversational กับ `dataset_text_field="text"`
   - *วิธีแก้:* ระบุ `remove_columns` ตอน `.map()` เพื่อให้เหลือเฉพาะคอลัมน์ `text`

## 5. สรุปผลและก้าวถัดไป (Conclusion & Next Steps)
- **สรุป:** การทดสอบ Sanity Check ผ่านเกณฑ์สำเร็จ (Exit Criteria ของ Issue #2 ผ่าน 100%)
- **ก้าวถัดไป:** เริ่มดำเนินการ Issue #3: Full Training Run บน `synthetic_train.jsonl` (100 ข้อ) + `synthetic_val.jsonl` (18 ข้อ) จำนวน 3 Epochs
