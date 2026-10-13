import argparse
import os
import sys

# ป้องกัน Memory Fragmentation บน CUDA
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ป้องกัน Windows console encoding error (CP1252) กับข้อความภาษาไทยและ Emoji
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import torch
import trl.trainer.sft_trainer
import trl.trainer.utils
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from trl import SFTConfig, SFTTrainer

# ป้องกัน fused_lm_head บน Windows Native เนื่องจาก Triton kernel (_ChunkedLogProbFunction) ไม่รองรับบน Windows
trl.trainer.sft_trainer.add_fused_lm_head = lambda *args, **kwargs: None
trl.trainer.utils.add_fused_lm_head = lambda *args, **kwargs: None


class WindowsSFTTrainer(SFTTrainer):
    """SFTTrainer สำหรับ Windows Native: bypass fused_lm_head (Triton) และใช้ compute_loss ดั้งเดิมของ Trainer"""

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        return super(SFTTrainer, self).compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA Fine-tuning for ThaiTax Assistant"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Base model ID",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models/qwen2.5-3b-thaitax-adapter",
        help="Adapter output path",
    )
    parser.add_argument(
        "--sanity-check",
        action="store_true",
        help="Run quick overfit check on first 15 samples",
    )
    parser.add_argument(
        "--epochs", type=int, default=3, help="Number of training epochs"
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Per device batch size (ปรับเป็น 1 เพื่อป้องกัน OOM บน 12GB VRAM)",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=8,
        help="Gradient accumulation steps (1 * 8 = effective batch size 8)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=1536,
        help="Maximum sequence length in tokens",
    )
    return parser.parse_args()


def load_model_and_tokenizer(model_id: str):
    print(f"📥 กำลังโหลด Base Model แบบ 4-bit: {model_id} ...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    # เตรียมโมเดลเพื่อเปิดใช้งาน gradient checkpointing และ freeze weights
    model = prepare_model_for_kbit_training(model)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def get_lora_config() -> LoraConfig:
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def prepare_datasets(tokenizer, is_sanity_check: bool = False):
    print("📂 กำลังโหลดและแปลง Chat Template ของชุดข้อมูล...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": "data/processed/synthetic_train.jsonl",
            "val": "data/processed/synthetic_val.jsonl",
        },
    )

    def format_chat_template(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False)
            for msgs in batch["messages"]
        ]
        return {"text": texts}

    # แปลงและลบคอลัมน์เดิมออก เพื่อให้เหลือเฉพาะคอลัมน์ text ตามที่ระบุใน dataset_text_field
    train_ds = dataset["train"].map(
        format_chat_template,
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    val_ds = dataset["val"].map(
        format_chat_template,
        batched=True,
        remove_columns=dataset["val"].column_names,
    )

    if is_sanity_check:
        print("🧪 โหมด Sanity Check: ดึงเฉพาะ 15 ตัวอย่างแรกเพื่อทดสอบ Overfit")
        train_ds = train_ds.select(range(min(15, len(train_ds))))
        val_ds = None

    return train_ds, val_ds


def main():
    args = parse_args()

    # ถ้าเป็น sanity check ปรับ default epochs เป็น 15 เพื่อดูว่า loss วิ่งลง 0 ไหม
    if args.sanity_check:
        args.epochs = 15
        args.output_dir = "runs/sanity_check_adapter"

    model, tokenizer = load_model_and_tokenizer(args.model_id)
    train_dataset, val_dataset = prepare_datasets(tokenizer, args.sanity_check)
    peft_config = get_lora_config()

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="steps" if not args.sanity_check else "no",
        save_steps=20,
        eval_strategy="steps" if val_dataset is not None else "no",
        eval_steps=10,
        seed=42,
        data_seed=42,
        report_to=["tensorboard"],
        dataset_text_field="text",
        max_length=args.max_seq_len,
        torch_empty_cache_steps=1,
    )

    trainer = WindowsSFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
        args=training_args,
    )

    print("🚀 เริ่มต้นกระบวนการเทรน QLoRA...")
    trainer.train()

    print(f"💾 กำลังบันทึก LoRA Adapter ไปยัง: {args.output_dir}")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("✅ การเทรนเสร็จสมบูรณ์เรียบร้อย!")


if __name__ == "__main__":
    main()
