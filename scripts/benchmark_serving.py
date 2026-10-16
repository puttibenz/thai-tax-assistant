"""Serving & Quantization Benchmark for Week 13 / Issue #59 (EXP-012).

Benchmarks Ollama serving latency, TTFT, generation throughput (tokens/sec),
and agent accuracy across quantized models on RTX 3060 12GB.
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

import httpx

from src.agent.guardrails import is_true_refusal as guardrail_is_true_refusal
from src.agent.loop import AgentLoop
from src.agent.tools import TaxTools
from src.chunking.schema import Chunk
from src.evaluation.citation import verify_citations
from src.retrieval.bm25 import BM25Retriever

DEFAULT_TEST_SET = "data/eval/test.jsonl"
DEFAULT_CHUNKS_PATH = "data/processed/chunks.jsonl"
DEFAULT_OUTPUT_PATH = "data/eval/serving_benchmark_results.json"
OLLAMA_BASE_URL = "http://localhost:11434"


class OllamaModelCallable:
    """Callable wrapper that calls Ollama OpenAI-compatible chat API with streaming metrics."""

    def __init__(
        self,
        model_name: str,
        base_url: str = OLLAMA_BASE_URL,
        timeout: float = 60.0,
    ) -> None:
        self.model_name = model_name
        self.endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
        self.timeout = timeout
        self.call_history: list[dict[str, Any]] = []

    def __call__(self, messages: list[dict[str, str]]) -> str:
        """Call Ollama chat API via HTTP streaming to measure TTFT and tokens/s."""
        formatted_messages: list[dict[str, str]] = []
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

        payload = {
            "model": self.model_name,
            "messages": formatted_messages,
            "stream": True,
            "temperature": 0.0,
            "max_tokens": 1024,
        }

        req_start = time.perf_counter()
        first_token_time = None
        collected_chunks: list[str] = []
        token_count = 0

        with httpx.Client(timeout=self.timeout) as client:
            with client.stream("POST", self.endpoint, json=payload) as response:
                if response.status_code != 200:
                    err_msg = response.read().decode("utf-8", errors="replace")
                    raise RuntimeError(
                        f"Ollama API Error ({response.status_code}): {err_msg}"
                    )

                for line in response.iter_lines():
                    if not line:
                        continue
                    if line.startswith("data: "):
                        data_str = line[6:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            delta = data["choices"][0]["delta"]
                            content = delta.get("content", "")
                            if content:
                                if first_token_time is None:
                                    first_token_time = time.perf_counter()
                                collected_chunks.append(content)
                                token_count += 1
                        except Exception:  # noqa: BLE001
                            continue

        total_time = time.perf_counter() - req_start
        ttft_s = (first_token_time - req_start) if first_token_time else total_time
        gen_time = (
            (time.perf_counter() - first_token_time) if first_token_time else 0.001
        )
        tokens_per_sec = token_count / gen_time if gen_time > 0 else 0.0

        full_response = "".join(collected_chunks)

        self.call_history.append(
            {
                "ttft_ms": round(ttft_s * 1000, 2),
                "total_time_s": round(total_time, 3),
                "token_count": token_count,
                "tokens_per_sec": round(tokens_per_sec, 2),
            }
        )

        return full_response


def select_representative_subset(test_set_path: Path) -> list[dict[str, Any]]:
    """เลือกชุดทดสอบตัวแทน 15 ข้อ ครอบคลุมทั้ง 6 หมวดคำถาม."""
    with open(test_set_path, encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    target_counts = {
        "out_of_scope": 2,
        "adversarial": 2,
        "direct_lookup": 4,
        "calculation": 4,
        "multi_article": 2,
        "temporal": 1,
    }

    selected: list[dict[str, Any]] = []
    collected_per_type: dict[str, int] = {k: 0 for k in target_counts}

    for c in cases:
        c_type = c.get("type", "direct_lookup")
        if (
            c_type in target_counts
            and collected_per_type[c_type] < target_counts[c_type]
        ):
            selected.append(c)
            collected_per_type[c_type] += 1

    return selected


def run_benchmark_for_model(
    model_name: str,
    test_cases: list[dict[str, Any]],
    tools: TaxTools,
) -> dict[str, Any]:
    """รัน Benchmark บนชุดคำถามตัวแทนสำหรับโมเดลที่กำหนด."""
    print(f"\n⚡ กำลังรัน Benchmark: {model_name} (จำนวน {len(test_cases)} ข้อ)...")

    model_caller = OllamaModelCallable(model_name=model_name)
    agent_loop = AgentLoop(
        tools=tools.get_tools_map(),
        model_callable=model_caller,
        max_iterations=4,
        enable_guardrails=True,
    )

    results: list[dict[str, Any]] = []
    category_metrics: dict[str, dict[str, Any]] = {}

    for idx, case in enumerate(test_cases, 1):
        q_id = case.get("id", f"case-{idx}")
        q_type = case.get("type", "unknown")
        question = case["question"]

        print(
            f"  [{idx:02d}/{len(test_cases):02d}] ({q_type}) {question[:45]}...",
            end="",
            flush=True,
        )

        case_start = time.perf_counter()
        agent_out = agent_loop.run(question)
        case_latency = time.perf_counter() - case_start

        final_answer = agent_out["answer"]
        iterations = agent_out["iterations"]
        guardrail_info = agent_out.get("guardrail") or {}

        # ตรวจสอบ Citation
        is_refusal = guardrail_is_true_refusal(final_answer)

        if is_refusal:
            citation_precision = 1.0
            hallucinated_citations = []
        else:
            verify_res = verify_citations(
                answer=final_answer,
                chunks=agent_out.get("session_chunks", []),
            )
            citation_precision = verify_res.get("precision", 1.0)
            hallucinated_citations = verify_res.get("hallucinated_citations", [])

        # ตรวจสอบ Refusal Accuracy
        if q_type in ["out_of_scope", "adversarial"]:
            is_refusal_correct = is_refusal
        else:
            is_refusal_correct = not is_refusal

        # ดึงค่า TTFT และ Tokens/s จากการเรียกในรอบนี้
        recent_calls = model_caller.call_history[-iterations:] if iterations > 0 else []
        avg_ttft = (
            sum(c["ttft_ms"] for c in recent_calls) / len(recent_calls)
            if recent_calls
            else 0.0
        )
        avg_tok_s = (
            sum(c["tokens_per_sec"] for c in recent_calls) / len(recent_calls)
            if recent_calls
            else 0.0
        )

        print(f" -> {case_latency:.2f}s | TTFT: {avg_ttft:.0f}ms | {avg_tok_s:.1f} t/s")

        case_res = {
            "id": q_id,
            "type": q_type,
            "question": question,
            "iterations": iterations,
            "latency_s": round(case_latency, 2),
            "avg_ttft_ms": round(avg_ttft, 2),
            "tokens_per_sec": round(avg_tok_s, 2),
            "is_refusal": is_refusal,
            "is_refusal_correct": is_refusal_correct,
            "citation_precision": citation_precision,
            "hallucinated_citations": hallucinated_citations,
            "guardrail_triggered": guardrail_info.get("triggered", False),
        }
        results.append(case_res)

        if q_type not in category_metrics:
            category_metrics[q_type] = {
                "count": 0,
                "latencies": [],
                "ttfts": [],
                "tok_speeds": [],
                "refusal_correct_count": 0,
                "citation_precisions": [],
            }
        cat = category_metrics[q_type]
        cat["count"] += 1
        cat["latencies"].append(case_latency)
        cat["ttfts"].append(avg_ttft)
        cat["tok_speeds"].append(avg_tok_s)
        if is_refusal_correct:
            cat["refusal_correct_count"] += 1
        cat["citation_precisions"].append(citation_precision)

    # คำนวณภาพรวม
    all_latencies = [r["latency_s"] for r in results]
    all_ttfts = [r["avg_ttft_ms"] for r in results]
    all_tok_s = [r["tokens_per_sec"] for r in results]
    overall_refusal_acc = sum(1 for r in results if r["is_refusal_correct"]) / len(
        results
    )
    overall_citation_prec = sum(r["citation_precision"] for r in results) / len(results)

    summary = {
        "model_name": model_name,
        "sample_size": len(results),
        "avg_latency_s": round(sum(all_latencies) / len(all_latencies), 2),
        "avg_ttft_ms": round(sum(all_ttfts) / len(all_ttfts), 2),
        "avg_tokens_per_sec": round(sum(all_tok_s) / len(all_tok_s), 2),
        "overall_refusal_accuracy": round(overall_refusal_acc * 100, 2),
        "overall_citation_precision": round(overall_citation_prec * 100, 2),
        "category_breakdown": {
            k: {
                "count": v["count"],
                "avg_latency_s": round(sum(v["latencies"]) / len(v["latencies"]), 2),
                "avg_ttft_ms": round(sum(v["ttfts"]) / len(v["ttfts"]), 2),
                "avg_tokens_per_sec": round(
                    sum(v["tok_speeds"]) / len(v["tok_speeds"]), 2
                ),
                "refusal_acc": round(v["refusal_correct_count"] / v["count"] * 100, 2),
                "citation_prec": round(
                    sum(v["citation_precisions"]) / len(v["citation_precisions"]) * 100,
                    2,
                ),
            }
            for k, v in category_metrics.items()
        },
        "detailed_results": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Serving & Quantization Benchmark (EXP-012)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen2.5:3b-instruct-q4_K_M"],
        help="รายชื่อโมเดล Ollama ที่ต้องการทดสอบเปรียบเทียบ",
    )
    parser.add_argument(
        "--test-set",
        type=str,
        default=DEFAULT_TEST_SET,
        help="Path ไปยังไฟล์ test.jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="Path สำหรับบันทึกไฟล์ผลลัพธ์ JSON",
    )
    args = parser.parse_args()

    test_path = Path(args.test_set)
    chunks_path = Path(DEFAULT_CHUNKS_PATH)

    if not test_path.exists():
        print(f"❌ ไม่พบไฟล์ชุดทดสอบที่ {test_path}")
        sys.exit(1)

    print("📚 กำลังโหลด Retriever และเครื่องมือ Agent...")
    chunks = []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                chunks.append(Chunk.model_validate_json(line_str))

    retriever = BM25Retriever()
    retriever.index_chunks(chunks)
    tools = TaxTools(retriever=retriever)

    test_cases = select_representative_subset(test_path)
    print(f"🎯 เลือกชุดทดสอบตัวแทนสำเร็จ: {len(test_cases)} ข้อ")

    all_model_summaries = []
    for model_name in args.models:
        summary = run_benchmark_for_model(
            model_name=model_name,
            test_cases=test_cases,
            tools=tools,
        )
        all_model_summaries.append(summary)

    # บันทึกผลลัพธ์
    out_file = Path(args.output)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_model_summaries, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print("🏆 สรุปตารางเปรียบเทียบประสิทธิภาพการ Serving (EXP-012 Scorecard)")
    print("=" * 75)
    print(
        f"{'Model':<30} | {'TTFT (ms)':<10} | {'Speed (t/s)':<12} | {'Latency (s)':<12} | {'Citation Prec':<12}"
    )
    print("-" * 75)
    for s in all_model_summaries:
        print(
            f"{s['model_name']:<30} | "
            f"{s['avg_ttft_ms']:<10.1f} | "
            f"{s['avg_tokens_per_sec']:<12.1f} | "
            f"{s['avg_latency_s']:<12.2f} | "
            f"{s['overall_citation_precision']:<12.1f}%"
        )
    print("=" * 75)
    print(f"💾 บันทึกผลการทดสอบฉบับเต็มลง: {out_file}")


if __name__ == "__main__":
    main()
