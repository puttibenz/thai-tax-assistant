"""Merge QLoRA adapter into base model for standalone serving & quantization.

Merges models/qwen2.5-3b-thaitax-adapter into Qwen/Qwen2.5-3B-Instruct
to create standalone full-precision/bfloat16 weights ready for GGUF conversion.
"""

import argparse
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_ADAPTER_PATH = "models/qwen2.5-3b-thaitax-adapter"
DEFAULT_OUTPUT_DIR = "models/qwen2.5-3b-thaitax-merged"


def merge_lora_weights(
    base_model_id: str,
    adapter_path: str,
    output_dir: str,
    device: str = "cpu",
) -> None:
    """รวมน้ำหนัก LoRA เข้ากับโมเดลหลักและบันทึกเป็น Standalone Checkpoint."""
    start_time = time.time()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("🚀 เริ่มต้นกระบวนการผสานน้ำหนัก (Merge LoRA Weights)")
    print(f"📦 โมเดลฐาน (Base Model): {base_model_id}")
    print(f"🧩 LoRA Adapter: {adapter_path}")
    print(f"💾 โฟลเดอร์ปลายทาง (Output): {output_dir}")
    print(f"⚙️ อุปกรณ์ประมวลผล: {device}")
    print("=" * 60)

    # 1. โหลด Tokenizer
    print("\n1/4 ⏳ กำลังโหลด Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path if Path(adapter_path).exists() else base_model_id,
        trust_remote_code=True,
    )

    # 2. โหลด Base Model ในระดับ bfloat16/float16
    print("\n2/4 ⏳ กำลังโหลด Base Model (bfloat16)...")
    torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map=device,
        trust_remote_code=True,
    )

    # 3. สวม LoRA Adapter และ Merge
    print("\n3/4 ⏳ กำลังสวม LoRA Adapter และดำเนินการ merge_and_unload()...")
    peft_model = PeftModel.from_pretrained(
        base_model,
        adapter_path,
        torch_dtype=torch_dtype,
    )
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    # 4. บันทึกผลลัพธ์
    print(f"\n4/4 💾 กำลังบันทึก Standalone Model ลง {output_dir}...")
    merged_model.save_pretrained(
        output_dir,
        safe_serialization=True,
        max_shard_size="4GB",
    )
    tokenizer.save_pretrained(output_dir)

    elapsed = time.time() - start_time
    total_size_mb = sum(f.stat().st_size for f in out_path.glob("*.safetensors")) / (
        1024 * 1024
    )

    print("\n" + "=" * 60)
    print("✅ การผสานโมเดลสำเร็จสมบูรณ์!")
    print(f"⏱️ เวลาที่ใช้: {elapsed:.2f} วินาที")
    print(f"📁 ขนาดไฟล์ Safetensors รวม: {total_size_mb:,.1f} MB")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter into base model for GGUF/Ollama conversion",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help="HuggingFace model ID หรือ local path ของโมเดลฐาน",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=DEFAULT_ADAPTER_PATH,
        help="Path ไปยังโฟลเดอร์ LoRA adapter",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Path โฟลเดอร์ปลายทางสำหรับบันทึกโมเดลที่ merge แล้ว",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="อุปกรณ์ประมวลผล ('cuda' หรือ 'cpu')",
    )

    args = parser.parse_args()
    merge_lora_weights(
        base_model_id=args.base_model,
        adapter_path=args.adapter_path,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
