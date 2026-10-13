import sys

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# ป้องกันปัญหา Windows Console แสดงผลภาษาไทยและ Emoji ผิดพลาด (CP1252)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "models/qwen2.5-3b-thaitax-adapter"


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int = 512) -> str:
    """สร้างคำตอบจากโมเดลโดยตัด Input Prompt Token ออก"""
    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # ใช้ Greedy Decoding เพื่อเปรียบเทียบผลลัพธ์แบบตรงไปตรงมา
        )

    input_length = model_inputs.input_ids.shape[1]
    response_tokens = generated_ids[0][input_length:]

    return tokenizer.decode(response_tokens, skip_special_tokens=True).strip()


def main():
    # 1. ตั้งค่า 4-bit Quantization (NF4) เพื่อประหยัด VRAM บน RTX 3060 12GB (~3.5 GB)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"Loading Base Model and Tokenizer: {BASE_MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
    )

    # 2. ชุดคำถามทดสอบครอบคลุมค่าลดหย่อน ประเภทเงินได้ และเงื่อนไขภาษี
    # หมายเหตุ: [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]
    test_questions = [
        "ดอกเบี้ยเงินกู้ยืมเพื่อซื้อที่อยู่อาศัยสามารถนำมาหักลดหย่อนภาษีได้เท่าไหร่ และมีเงื่อนไขอย่างไร?",
        "ขายของออนไลน์มีรายได้ 500,000 บาท จัดเป็นเงินได้พึงประเมินประเภทใด และหักค่าใช้จ่ายอย่างไรได้บ้าง?",
        "เงินได้จากเงินเดือนประจำและโบนัส จัดเป็นเงินได้ประเภทใดตามประมวลรัษฎากร?",
    ]

    # 3. รันคำตอบจาก Base Model
    print("\n[1/3] กำลังทดสอบคำตอบจาก Base Model (Qwen2.5-3B-Instruct)...")
    base_answers = []
    for idx, q in enumerate(test_questions, 1):
        print(f"  - กำลังตอบคำถามข้อที่ {idx}...")
        ans = generate_answer(base_model, tokenizer, q)
        base_answers.append(ans)

    # 4. สวม LoRA Adapter เข้ากับ Base Model
    print(f"\n[2/3] กำลังโหลด LoRA Adapter จาก {ADAPTER_PATH} ...")
    finetuned_model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

    # 5. รันคำตอบจาก Fine-tuned Model
    print("\n[3/3] กำลังทดสอบคำตอบจาก Fine-tuned Model (QLoRA Adapter)...")
    finetuned_answers = []
    for idx, q in enumerate(test_questions, 1):
        print(f"  - กำลังตอบคำถามข้อที่ {idx}...")
        ans = generate_answer(finetuned_model, tokenizer, q)
        finetuned_answers.append(ans)

    # 6. แสดงผลลัพธ์เปรียบเทียบ
    print("\n" + "=" * 80)
    print("ผลการเปรียบเทียบคำตอบ: Base Model vs QLoRA Fine-tuned Model")
    print("=" * 80)

    for i, (q, base_ans, ft_ans) in enumerate(
        zip(test_questions, base_answers, finetuned_answers), 1
    ):
        print(f"\n📌 [ข้อที่ {i}] คำถาม: {q}")
        print("-" * 80)
        print(f"🔵 [Base Model (Qwen2.5-3B-Instruct)]:\n{base_ans}")
        print("-" * 80)
        print(f"🟢 [Fine-tuned Model (QLoRA Adapter)]:\n{ft_ans}")
        print("=" * 80)


if __name__ == "__main__":
    main()
