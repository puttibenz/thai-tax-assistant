import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR))
from src.chunking.schema import Chunk  # noqa: E402
from src.generation.prompt import (  # noqa: E402
    SYSTEM_INSTRUCTION,
    build_user_prompt,
)
from src.retrieval.bm25 import BM25Retriever  # noqa: E402

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "models/qwen2.5-3b-thaitax-adapter"
DEFAULT_TEST_SET = "data/eval/test.jsonl"
DEFAULT_CHUNKS_PATH = "data/processed/chunks.jsonl"
DEFAULT_OUTPUT_PATH = "data/eval/system_comparison_results.json"
SYSTEM_INSTRUCTION_PROMPT_ONLY = (
    "คุณคือผู้เชี่ยวชาญให้คำแนะนำภาษีเงินได้บุคคลธรรมดาของไทย ประจำปีภาษี 2568 "
    "จงตอบคำถามต่อไปนี้อย่างถูกต้อง ชัดเจน และระบุเงื่อนไขหรือมาตราที่เกี่ยวข้องตามหลักกฎหมายภาษี"
)


def load_chunks(file_path: str = DEFAULT_CHUNKS_PATH) -> list[Chunk]:
    """โหลด Chunks เอกสารกฎหมายจากไฟล์ JSONL พร้อมตรวจสอบ Schema"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ chunks ที่: {path}")

    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                chunks.append(Chunk.model_validate_json(line_str))
    print(f"✓ โหลด Chunks สำเร็จทั้งหมด: {len(chunks):,} ชิ้น")
    return chunks


def load_test_set(
    file_path: str = DEFAULT_TEST_SET, limit: int | None = None
) -> list[dict[str, Any]]:
    """โหลดชุดคำถามทดสอบ (Test Set) จากไฟล์ JSONL"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ test set ที่: {path}")
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                cases.append(json.loads(line_str))
    if limit and limit > 0:
        cases = cases[:limit]
        print(f"✓ โหลด Test Set (จำกัดจำนวน Smoke Test): {len(cases)} ข้อ")
    else:
        print(f"✓ โหลด Test Set ชุดเต็ม: {len(cases)} ข้อ")
    return cases


def setup_retriever(chunks: list[Chunk]) -> BM25Retriever:
    """สร้างและทำดัชนี BM25 Retriever สำหรับค้นหาเอกสาร"""
    print("กำลังสร้างดัชนี BM25 Retriever...")
    retriever = BM25Retriever()
    retriever.index_chunks(chunks)
    print("✓ สร้างดัชนี BM25 เสร็จสมบูรณ์")
    return retriever


def build_system_a_prompt(tokenizer, query: str) -> str:
    """สร้าง Prompt สำหรับ System A: Prompt Only (ไม่ต่อ RAG / ไม่มีเอกสารอ้างอิง)"""
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION_PROMPT_ONLY},
        {"role": "user", "content": query.strip()},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_rag_prompt(
    tokenizer, query: str, retrieved_chunks: list[dict[str, Any]]
) -> str:
    """สร้าง Prompt สำหรับ System B & C: RAG (ใส่ Context เอกสารอ้างอิง และกฎเหล็ก)"""
    capped_chunks = []
    for c in retrieved_chunks:
        c_copy = dict(c)
        text = c_copy.get("text", "")
        if len(text) > 350:
            c_copy["text"] = text[:350] + "... [ตัดข้อความเพื่อความกระชับ]"
        capped_chunks.append(c_copy)

    user_content = build_user_prompt(query, capped_chunks)
    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def get_bnb_config() -> BitsAndBytesConfig:
    """ตั้งค่า 4-bit NormalFloat (NF4) เพื่อประหยัด VRAM บน RTX 3060 12GB"""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_base_model(model_id: str = BASE_MODEL_ID):
    """โหลด Tokenizer และ Base Model (4-bit NF4)"""
    print(f"กำลังโหลด Tokenizer และ Base Model: {model_id} ...")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.truncation_side = "left"
    bnb_config = get_bnb_config()
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    print("✓ โหลด Base Model สำเร็จ")
    return base_model, tokenizer


def attach_adapter(base_model, adapter_path: str = ADAPTER_PATH):
    """สวม LoRA Adapter เข้ากับ Base Model เดิมโดยไม่ต้องโหลดโมเดลใหม่"""
    print(f"กำลังสวม LoRA Adapter จาก: {adapter_path} ...")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    print("✓ สวม LoRA Adapter สำเร็จ (พร้อมรัน System C)")
    return model


def generate_response(
    model, tokenizer, prompt_text: str, max_new_tokens: int = 512
) -> tuple[str, float]:
    """สร้างคำตอบพร้อมวัดเวลา Latency (วินาที)"""
    model_inputs = tokenizer(
        [prompt_text], return_tensors="pt", max_length=1536, truncation=True
    ).to(model.device)
    start_time = time.time()
    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # Greedy search เพื่อความแม่นยำในการวัดผล
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )
    latency = round(time.time() - start_time, 2)
    input_length = model_inputs.input_ids.shape[1]
    response_tokens = generated_ids[0][input_length:]
    response_text = tokenizer.decode(response_tokens, skip_special_tokens=True).strip()

    del model_inputs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return response_text, latency


def set_seed(seed: int = 42) -> None:
    """กำหนด Seed เพื่อความแน่นอนในการทำซ้ำ (Reproducibility)"""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)
    parser = argparse.ArgumentParser(
        description="Benchmark 3 Systems (Prompt-only vs RAG-Base vs RAG-Fine-tuned)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="จำกัดจำนวนข้อสำหรับ Smoke Test (เช่น --limit 3)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=3,
        help="จำนวน Context Chunks ที่จะดึงผ่าน BM25 (ค่าเริ่มต้น: 3)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="พาธไฟล์ JSON ที่จะบันทึกผลลัพธ์",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("เริ่มกระบวนการ Benchmark เปรียบเทียบ 3 ระบบ (Week 10)")
    print("=" * 80)

    # 1. โหลดข้อมูล Chunks และเตรียม Retriever
    chunks = load_chunks(DEFAULT_CHUNKS_PATH)
    retriever = setup_retriever(chunks)

    # 2. โหลด Test Set
    cases = load_test_set(DEFAULT_TEST_SET, limit=args.limit)

    # 3. เตรียม Context ล่วงหน้าสำหรับทุกคำถาม (เพื่อความเท่าเทียมระหว่าง B และ C)
    print("\nกำลังดึงเอกสารอ้างอิง (Retrieval) สำหรับทุกคำถาม...")
    for idx, case in enumerate(cases, start=1):
        q = case["question"]
        case["retrieved_chunks"] = retriever.search(q, limit=args.top_k)
    print(f"✓ ดึง Context (Top-{args.top_k}) เตรียมไว้ครบ {len(cases)} ข้อ")

    # 4. โหลด Base Model
    base_model, tokenizer = load_base_model(BASE_MODEL_ID)

    # โครงสร้างสำหรับเก็บผลลัพธ์
    results = []

    # 5. รัน System A (Prompt Only) และ System B (RAG + Base)
    print("\n" + "-" * 40)
    print("[Phase 1/2] กำลังทดสอบ System A (Prompt Only) และ System B (RAG + Base)...")
    print("-" * 40)

    for idx, case in enumerate(cases, start=1):
        q = case["question"]
        retrieved = case["retrieved_chunks"]
        print(f"[{idx}/{len(cases)}] ข้อ {case.get('id', idx)}: {q[:45]}...")

        # System A: Prompt Only
        prompt_a = build_system_a_prompt(tokenizer, q)
        ans_a, lat_a = generate_response(base_model, tokenizer, prompt_a)

        # System B: RAG + Base
        prompt_b = build_rag_prompt(tokenizer, q, retrieved)
        ans_b, lat_b = generate_response(base_model, tokenizer, prompt_b)

        # บันทึกข้อมูลเบื้องต้น
        results.append(
            {
                "id": case.get("id", f"case-{idx}"),
                "type": case.get("type", "unknown"),
                "year": case.get("year", "2568"),
                "question": q,
                "expected_answer": case.get("expected_answer", ""),
                "gold_citations": case.get("gold_citations", []),
                "retrieved_chunks": [
                    {
                        "chunk_id": c.get("chunk_id"),
                        "score": c.get("score"),
                        "metadata": c.get("metadata", {}),
                    }
                    for c in retrieved
                ],
                "system_a": {
                    "response": ans_a,
                    "latency_seconds": lat_a,
                },
                "system_b": {
                    "response": ans_b,
                    "latency_seconds": lat_b,
                },
                "system_c": {},  # จะเติมใน Phase ถัดไป
            }
        )

    # 6. สวม LoRA Adapter เข้ากับ Base Model เพื่อเปลี่ยนเป็น System C
    print("\n" + "-" * 40)
    print("[Phase 2/2] กำลังสวม LoRA Adapter เพื่อทดสอบ System C (RAG + Fine-tuned)...")
    print("-" * 40)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    finetuned_model = attach_adapter(base_model, ADAPTER_PATH)

    for idx, (case, res) in enumerate(zip(cases, results), start=1):
        q = case["question"]
        retrieved = case["retrieved_chunks"]
        print(f"[{idx}/{len(cases)}] System C ข้อ {res['id']}...")

        prompt_c = build_rag_prompt(tokenizer, q, retrieved)
        ans_c, lat_c = generate_response(finetuned_model, tokenizer, prompt_c)

        res["system_c"] = {
            "response": ans_c,
            "latency_seconds": lat_c,
        }

    # 7. บันทึกผลลัพธ์ลงไฟล์ JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print(f"✓ สำเร็จ! บันทึกผลลัพธ์ 3 ระบบครบ {len(results)} ข้อ ที่: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
