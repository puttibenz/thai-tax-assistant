import argparse
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.agent.loop import AgentLoop, parse_tool_call
from src.agent.tools import TaxTools
from src.chunking.schema import Chunk
from src.retrieval.bm25 import BM25Retriever

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "models/qwen2.5-3b-thaitax-adapter"
DEFAULT_CHUNKS_PATH = "data/processed/chunks.jsonl"


def get_bnb_config() -> BitsAndBytesConfig:
    """ตั้งค่า 4-bit NormalFloat (NF4) เพื่อประหยัด VRAM บน RTX 3060 12GB."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_model_and_tokenizer(use_adapter: bool = True):
    """โหลด Tokenizer และโมเดล Qwen2.5 (พร้อม LoRA Adapter ถ้ามี)."""
    print(f"📦 กำลังโหลด Tokenizer และโมเดลฐาน: {BASE_MODEL_ID} (4-bit NF4)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.truncation_side = "left"

    bnb_config = get_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if use_adapter and Path(ADAPTER_PATH).exists():
        print(f"🔗 กำลังสวม LoRA Adapter จาก: {ADAPTER_PATH} ...")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        print("✓ สวม Adapter สำเร็จ (ระบบพร้อมทำงานในโหมด Fine-tuned Agent)")
    else:
        print("ℹ️ ใช้งานในโหมด Base Model (ไม่มี Adapter)")

    return model, tokenizer


def load_retriever() -> BM25Retriever:
    """โหลด Chunks กฎหมายและสร้าง BM25 Index."""
    chunks_file = Path(DEFAULT_CHUNKS_PATH)
    if not chunks_file.exists():
        print(f"⚠️ ไม่พบไฟล์ {DEFAULT_CHUNKS_PATH} ระบบจะใช้ fallback keyword search")
        return None

    print(f"📚 กำลังโหลดข้อความกฎหมายจาก {DEFAULT_CHUNKS_PATH} ...")
    chunks = []
    with open(chunks_file, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                chunks.append(Chunk.model_validate_json(line_str))
    print(f"✓ โหลด Chunks ทั้งหมด {len(chunks):,} รายการ")

    retriever = BM25Retriever()
    retriever.index_chunks(chunks)
    print("✓ สร้างดัชนี BM25 Retriever เรียบร้อย")
    return retriever


def create_model_callable(model, tokenizer):
    """สร้าง wrapper callable สำหรับป้อนให้กับ AgentLoop."""

    def model_callable(messages: list[dict[str, str]]) -> str:
        # ปรับ format role='tool' ให้เข้ากับ chat template หากจำเป็น
        formatted_messages = []
        for m in messages:
            if m.get("role") == "tool":
                formatted_messages.append(
                    {
                        "role": "user",
                        "content": f"[ผลลัพธ์จากเครื่องมือ]\n{m.get('content', '')}",
                    }
                )
            else:
                formatted_messages.append(m)

        prompt_text = tokenizer.apply_chat_template(
            formatted_messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,  # Greedy decoding เพื่อความแน่นอนของ tool calling
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs.input_ids.shape[1]
        output_tokens = generated_ids[0][input_len:]
        return tokenizer.decode(output_tokens, skip_special_tokens=True).strip()

    return model_callable


def run_single_query(agent_loop: AgentLoop, query: str):
    """รันคำถาม 1 ข้อพร้อมแสดง Trace การทำงานทีละ Step."""
    print("\n" + "=" * 65)
    print(f"❓ คำถาม: {query}")
    print("=" * 65)

    start_time = time.time()
    result = agent_loop.run(query)
    elapsed = time.time() - start_time

    print(
        f"\n⏱️ ใช้เวลาทั้งหมด: {elapsed:.2f} วินาที | จำนวนรอบที่วน: {result['iterations']} รอบ | สถานะ: {result['finish_reason']}"
    )
    print("-" * 65)
    print("📜 Trace ขั้นตอนการคิดและการเรียกใช้เครื่องมือ:")

    step_count = 1
    for msg in result["messages"]:
        role = msg.get("role")
        content = msg.get("content", "")

        if role == "assistant":
            tool_call = parse_tool_call(content)
            if tool_call and tool_call.get("name") != "__error__":
                print(
                    f"\n[รอบที่ {step_count}] 🤖 โมเดลตัดสินใจเรียกใช้เครื่องมือ: '{tool_call.get('name')}'"
                )
                print(content.strip())
                step_count += 1
            else:
                print("\n[คำตอบสุดท้าย] 🎯 คำตอบสรุปจากโมเดล:")
                print(content.strip())
        elif role == "tool":
            print("  └─ 🛠️ ผลลัพธ์จาก Tool ส่งกลับเข้า Agent:")
            # แสดงเฉพาะ 200 ตัวอักษรแรกเพื่อความกระชับ
            snippet = content.strip().replace("\n", " ")
            if len(snippet) > 220:
                snippet = snippet[:220] + "... [ตัดเพื่อแสดงผล]"
            print(f"     {snippet}")

    print("\n" + "=" * 65)
    print("✨ สรุปคำตอบสุดท้าย (Final Answer):")
    print(result["answer"])
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="ThaiTax Assistant - Agent Interactive CLI"
    )
    parser.add_argument(
        "--query", type=str, default=None, help="คำถามสำหรับรัน Smoke Test ครั้งเดียวแล้วออก"
    )
    parser.add_argument(
        "--no-adapter", action="store_true", help="รันโมเดล Base โดยไม่สวม Adapter"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=4, help="จำนวนรอบวน Loop สูงสุด"
    )
    args = parser.parse_args()

    print("=" * 65)
    print("🇹🇭 ThaiTax Assistant: Agent Loop + Tools Interactive CLI")
    print("   ประจำปีภาษี 2568 (RTX 3060 12GB Native Mode)")
    print("=" * 65)

    # 1. โหลดโมเดล
    model, tokenizer = load_model_and_tokenizer(use_adapter=not args.no_adapter)

    # 2. โหลดเครื่องมือ
    retriever = load_retriever()
    tax_tools = TaxTools(retriever=retriever)
    tools_map = tax_tools.get_tools_map()

    # 3. ประกอบ Agent Loop
    model_callable = create_model_callable(model, tokenizer)
    agent = AgentLoop(
        model_callable=model_callable,
        tools=tools_map,
        max_iterations=args.max_iterations,
    )

    # 4. โหมดรันคำถามเดียว (Smoke Test)
    if args.query:
        run_single_query(agent, args.query)
        return

    # 5. โหมด Interactive พิมพ์ถามสด
    print("\n💡 พร้อมรับคำถามแล้วครับ (พิมพ์ 'exit' หรือ 'quit' เพื่อออกจากโปรแกรม)")
    print("ตัวอย่างคำถามทดสอบ:")
    print("  - เงินเดือน 500,000 บาท ไม่มีรายได้อื่น เสียภาษีเท่าไร")
    print("  - เงินเดือนตาม ม. 40(1) หักค่าใช้จ่ายได้เท่าไร")
    print("  - ขายของออนไลน์เสียภาษีอย่างไร")
    print("-" * 65)

    while True:
        try:
            user_input = input("\n📝 ใส่คำถามของคุณ: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("👋 ปิดการทำงาน เรียบร้อยครับ")
                break
            run_single_query(agent, user_input)
        except KeyboardInterrupt:
            print("\n👋 ปิดการทำงาน")
            break


if __name__ == "__main__":
    main()
