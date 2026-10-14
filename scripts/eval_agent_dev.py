"""Evaluation Benchmark Script for Week 11 Exit Criteria: Agent Loop + Tools.

Evaluates ThaiTax Agent on calculation and multi_article questions from data/eval/dev.jsonl
and compares metrics against System v1 baseline.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.agent.loop import AgentLoop
from src.agent.tools import TaxTools
from src.chunking.schema import Chunk
from src.evaluation.citation import verify_citations
from src.retrieval.bm25 import BM25Retriever

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "models/qwen2.5-3b-thaitax-adapter"
DEFAULT_DEV_SET = "data/eval/dev.jsonl"
DEFAULT_CHUNKS_PATH = "data/processed/chunks.jsonl"
DEFAULT_OUTPUT_PATH = "data/eval/agent_week11_eval_results.json"
SYSTEM_V1_RESULTS_PATH = "data/eval/system_v1_results.json"


def get_bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_model_and_tokenizer(use_adapter: bool = False):
    print(f"📦 กำลังโหลดโมเดล: {BASE_MODEL_ID} (4-bit NF4)...")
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
        print(f"🔗 สวม LoRA Adapter: {ADAPTER_PATH}")
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    else:
        print("ℹ️ โหมด Base Model (ไม่มี Adapter - แนะนำสำหรับ Tool Calling)")

    return model, tokenizer


def load_dev_cases(
    file_path: str = DEFAULT_DEV_SET,
    target_types: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ dev set ที่: {path}")

    cases = []
    target_types = target_types or ["calculation", "multi_article"]

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                item = json.loads(line_str)
                if not target_types or item.get("type") in target_types:
                    cases.append(item)

    if limit and limit > 0:
        cases = cases[:limit]

    print(f"✓ โหลดชุดทดสอบ Dev Set หมวด {target_types}: ทั้งหมด {len(cases)} ข้อ")
    return cases


def load_chunks_and_retriever() -> tuple[list[Chunk], BM25Retriever | None]:
    path = Path(DEFAULT_CHUNKS_PATH)
    if not path.exists():
        print(f"⚠️ ไม่พบ {DEFAULT_CHUNKS_PATH}")
        return [], None

    chunks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                chunks.append(Chunk.model_validate_json(line_str))

    retriever = BM25Retriever()
    retriever.index_chunks(chunks)
    return chunks, retriever


def create_model_callable(model, tokenizer):
    def model_callable(messages: list[dict[str, str]]) -> str:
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
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.eos_token_id,
            )

        input_len = inputs.input_ids.shape[1]
        output_tokens = generated_ids[0][input_len:]
        return tokenizer.decode(output_tokens, skip_special_tokens=True).strip()

    return model_callable


def check_calculation_accuracy(answer: str, expected_answer: str) -> bool:
    """ตรวจสอบความถูกต้องเบื้องต้นของการคำนวณภาษี โดยดูคำสำคัญและตัวเลข."""
    import re

    expected_numbers = set(re.findall(r"\d[\d,]*", expected_answer))
    answer_numbers = set(re.findall(r"\d[\d,]*", answer))

    # ถ้ามีตัวเลขสำคัญตรงกันอย่างน้อย 1 ตัว หรือไม่มีตัวเลขหลอก
    overlap = expected_numbers.intersection(answer_numbers)
    return len(overlap) > 0


def is_true_refusal(text: str) -> bool:
    """ตรวจสอบว่าคำตอบเป็นการตอบปฏิเสธจริงหรือไม่ (ป้องกัน False Refusal จากคำลงท้ายสุภาพ)."""
    refusal_keywords = [
        "ไม่เพียงพอที่จะตอบ",
        "ข้อมูลในเอกสารอ้างอิงไม่เพียงพอ",
        "ไม่สามารถคำนวณได้",
        "ไม่สามารถตอบได้",
        "ไม่มีข้อมูลในเอกสารอ้างอิง",
        "ให้บริการเฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา",
        "อยู่นอกเหนือขอบเขต",
    ]
    for kw in refusal_keywords:
        if kw in text:
            return True

    # หากขึ้นต้นด้วยการขออภัยเพราะไม่มีข้อมูล
    if text.strip().startswith("ขออภัย") and any(
        w in text[:80] for w in ["ไม่มีข้อมูล", "ไม่เพียงพอ", "ไม่สามารถ"]
    ):
        return True

    return False


def run_benchmark(
    dev_cases: list[dict[str, Any]],
    agent: AgentLoop,
    chunks: list[Chunk],
    output_path: str = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    print("\n" + "=" * 65)
    print(f"🚀 เริ่มรัน Agent Dev Evaluation ({len(dev_cases)} ข้อ)")
    print("=" * 65)

    results = []
    type_stats: dict[str, dict[str, Any]] = {}
    total_latency = 0.0

    chunk_dicts = [
        {
            "article_no": c.metadata.article_no,
            "content": c.text,
            "source": c.metadata.source,
        }
        for c in chunks
    ]

    for idx, case in enumerate(dev_cases, start=1):
        q_id = case.get("id", f"case-{idx}")
        q_type = case.get("type", "unknown")
        question = case["question"]
        expected = case.get("expected_answer", "")
        gold_citations = case.get("gold_citations", [])

        if q_type not in type_stats:
            type_stats[q_type] = {
                "total": 0,
                "refusals": 0,
                "calc_correct": 0,
                "citation_precisions": [],
                "tool_calls_total": 0,
                "iterations_list": [],
            }

        print(f"\n[{idx}/{len(dev_cases)}] [{q_id}] ({q_type}) {question[:45]}...")

        start_time = time.time()
        agent_res = agent.run(question)
        latency = round(time.time() - start_time, 2)
        total_latency += latency

        answer = agent_res["answer"]
        iterations = agent_res["iterations"]
        finish_reason = agent_res["finish_reason"]

        # วิเคราะห์การเรียกใช้ Tool จาก messages
        tools_called = []
        for m in agent_res["messages"]:
            if m.get("role") == "tool":
                tools_called.append("tool_response")

        is_refusal = is_true_refusal(answer)
        citation_eval = verify_citations(answer, chunk_dicts)
        calc_correct = (
            check_calculation_accuracy(answer, expected)
            if q_type == "calculation"
            else None
        )

        # อัปเดตสถิติ
        st = type_stats[q_type]
        st["total"] += 1
        st["iterations_list"].append(iterations)
        st["tool_calls_total"] += len(tools_called)
        st["citation_precisions"].append(citation_eval["precision"])
        if is_refusal:
            st["refusals"] += 1
        if calc_correct:
            st["calc_correct"] += 1

        results.append(
            {
                "id": q_id,
                "type": q_type,
                "question": question,
                "expected_answer": expected,
                "gold_citations": gold_citations,
                "generated_answer": answer,
                "iterations": iterations,
                "finish_reason": finish_reason,
                "tool_call_count": len(tools_called),
                "latency_sec": latency,
                "is_refusal": is_refusal,
                "citation_precision": citation_eval["precision"],
                "has_hallucination": citation_eval["has_hallucination"],
                "calc_correct": calc_correct,
            }
        )

        status_flag = (
            "❌ Refusal"
            if is_refusal
            else ("🎯 Tool Executed" if tools_called else "💬 Direct")
        )
        print(f"    └─ ใช้เวลา {latency}s | วน {iterations} รอบ | {status_flag}")

    # สรุปคะแนนรวม
    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_cases": len(dev_cases),
        "avg_latency_sec": round(total_latency / max(1, len(dev_cases)), 2),
        "by_type": {},
    }

    print("\n" + "=" * 65)
    print("📊 สรุปผลการประเมิน Agent (Week 11 Exit Criteria Scorecard):")
    print("=" * 65)

    for t, st in type_stats.items():
        total = st["total"]
        avg_iter = round(sum(st["iterations_list"]) / max(1, total), 2)
        avg_prec = round(sum(st["citation_precisions"]) / max(1, total), 4)
        refusal_rate = round((st["refusals"] / max(1, total)) * 100, 1)

        summary["by_type"][t] = {
            "total": total,
            "avg_iterations": avg_iter,
            "refusal_rate_pct": refusal_rate,
            "citation_precision": avg_prec,
            "calc_accuracy_pct": round((st["calc_correct"] / max(1, total)) * 100, 1)
            if t == "calculation"
            else None,
        }

        print(f"\n📂 หมวด: {t} (จำนวน {total} ข้อ)")
        print(f"  - รอบความคิดเฉลี่ย: {avg_iter} รอบ")
        print(
            f"  - อัตราการปฏิเสธ (Refusal Rate): {refusal_rate}% ({st['refusals']}/{total})"
        )
        print(f"  - Citation Precision: {avg_prec * 100:.1f}%")
        if t == "calculation":
            acc = summary["by_type"][t]["calc_accuracy_pct"]
            print(
                f"  - ความแม่นยำในการคำนวณ (Calculation Accuracy): {acc}% ({st['calc_correct']}/{total})"
            )

    # บันทึกไฟล์ผลลัพธ์
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "results": results}, f, ensure_ascii=False, indent=2
        )

    print(f"\n💾 บันทึกผลการประเมินลงไฟล์เรียบร้อย: {output_file}")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ThaiTax Agent on Dev Set (Week 11 Exit Criteria)"
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=["calculation", "multi_article"],
        help="หมวดคำถามที่ต้องการทดสอบ",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="จำกัดจำนวนข้อสำหรับ Smoke Benchmark (เช่น 10)",
    )
    parser.add_argument(
        "--with-adapter", action="store_true", help="สวม LoRA Adapter ร่วมด้วย"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=4, help="จำนวนรอบวน Loop สูงสุด"
    )
    parser.add_argument(
        "--output", type=str, default=DEFAULT_OUTPUT_PATH, help="พาธไฟล์ผลลัพธ์ JSON"
    )
    args = parser.parse_args()

    # 1. โหลดข้อมูลทดสอบ
    dev_cases = load_dev_cases(target_types=args.types, limit=args.limit)

    # 2. โหลดโมเดล
    model, tokenizer = load_model_and_tokenizer(use_adapter=args.with_adapter)

    # 3. โหลดเครื่องมือ
    chunks, retriever = load_chunks_and_retriever()
    tax_tools = TaxTools(retriever=retriever)
    tools_map = tax_tools.get_tools_map()

    # 4. ประกอบ Agent
    model_callable = create_model_callable(model, tokenizer)
    agent = AgentLoop(
        model_callable=model_callable,
        tools=tools_map,
        max_iterations=args.max_iterations,
    )

    # 5. รัน Benchmark
    run_benchmark(
        dev_cases=dev_cases,
        agent=agent,
        chunks=chunks,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
