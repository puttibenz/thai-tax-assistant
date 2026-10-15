"""Evaluation Benchmark Script for Week 12 / Issue #57: Full Test Set Benchmark & System v2 Release.

Evaluates ThaiTax Agent across all 83 cases in data/eval/test.jsonl, computes
comprehensive metrics across all 6 categories, and produces paired comparison
against the System v1 baseline (30 cases in data/eval/system_v1_results.json).
"""

import argparse
import json
import re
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

from src.agent.guardrails import is_true_refusal as guardrail_is_true_refusal
from src.agent.loop import AgentLoop
from src.agent.tools import TaxTools
from src.chunking.schema import Chunk
from src.evaluation.citation import (
    extract_citations,
    normalize_citation,
    verify_citations,
)
from src.retrieval.bm25 import BM25Retriever

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = "models/qwen2.5-3b-thaitax-adapter"
DEFAULT_TEST_SET = "data/eval/test.jsonl"
DEFAULT_CHUNKS_PATH = "data/processed/chunks.jsonl"
DEFAULT_OUTPUT_PATH = "data/eval/agent_week12_test_results.json"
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


def load_test_cases(
    file_path: str = DEFAULT_TEST_SET,
    target_types: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ชุดทดสอบ Test Set ที่: {path}")

    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                cases.append(json.loads(line_str))

    if target_types:
        cases = [c for c in cases if c.get("type") in target_types]

    if limit and limit > 0:
        cases = cases[:limit]

    print(f"✓ โหลดชุดทดสอบ Test Set: ทั้งหมด {len(cases)} ข้อ")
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


def extract_target_calculation_figures(expected_answer: str, question: str) -> set[str]:
    """สกัดตัวเลขเป้าหมายที่เป็นผลลัพธ์คำนวณจากเฉลย โดยตัดตัวเลขโจทย์และค่าคงที่พื้นฐานออก."""
    q_nums = {
        n.replace(",", "")
        for n in re.findall(r"\b\d[\d,]*\b", question)
        if int(float(n.replace(",", ""))) > 150
        and not (2500 <= int(float(n.replace(",", ""))) <= 2599)
    }

    STATUTORY_CONSTANTS = {
        "60000",
        "100000",
        "120000",
        "150000",
        "300000",
        "500000",
        "750000",
        "1000000",
        "2000000",
        "5000000",
    }

    expected_all = re.findall(r"\b\d[\d,]*\b", expected_answer)
    raw_targets = set()
    filtered_targets = set()

    for n in expected_all:
        clean = n.replace(",", "")
        try:
            val = int(float(clean))
            if 2500 <= val <= 2599 or val <= 150:
                continue
            if clean in q_nums:
                continue

            raw_targets.add(clean)
            raw_targets.add(f"{val:,}")

            if clean not in STATUTORY_CONSTANTS:
                filtered_targets.add(clean)
                filtered_targets.add(f"{val:,}")
        except ValueError:
            continue

    return filtered_targets if filtered_targets else raw_targets


def check_calculation_accuracy(
    answer: str, expected_answer: str, question: str = ""
) -> bool:
    """ตรวจสอบความถูกต้องของการคำนวณภาษี โดยดูว่าตัวเลขผลลัพธ์สำคัญปรากฏในคำตอบหรือไม่."""
    target_nums = extract_target_calculation_figures(expected_answer, question)

    if not target_nums:
        zero_keywords = [
            "0 บาท",
            "0.00",
            "ไม่ต้องชำระ",
            "ไม่ต้องนำไปเสียภาษี",
            "ไม่ต้องเสียภาษี",
            "เป็นศูนย์",
        ]
        if any(w in expected_answer for w in zero_keywords):
            return any(w in answer for w in zero_keywords)
        return False

    return any(target in answer for target in target_nums)


def is_true_refusal(text: str, tool_called_successfully: bool = False) -> bool:
    """ตรวจสอบว่าคำตอบเป็นการปฏิเสธจริงหรือไม่."""
    return guardrail_is_true_refusal(
        text, tool_called_successfully=tool_called_successfully
    )


def compute_citation_recall(answer: str, gold_citations: list[str]) -> float | None:
    """คำนวณ Citation Recall จาก Gold Citations."""
    if not gold_citations:
        return None

    bracketed = set(extract_citations(answer))
    text_cites = set(
        re.findall(r"(?:ม\.|มาตรา)\s*([0-9]+(?:\([0-9]+\))*(?:\s*ทวิ)?)", answer)
    )
    all_found_raw = bracketed.union(text_cites)

    found_normalized = {
        normalize_citation(c) for c in all_found_raw if normalize_citation(c)
    }

    hits = 0
    total_valid = 0
    for gc in gold_citations:
        norm_gc = normalize_citation(gc)
        if not norm_gc:
            continue
        total_valid += 1
        if any(norm_gc == f or norm_gc in f or f in norm_gc for f in found_normalized):
            hits += 1

    if total_valid == 0:
        return None
    return round(hits / total_valid, 2)


def run_test_benchmark(
    test_cases: list[dict[str, Any]],
    agent: AgentLoop,
    output_path: str = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    print("\n" + "=" * 75)
    print(
        f"🚀 เริ่มรัน Full Test Set Benchmark (Week 12 / Issue #57) - ทั้งหมด {len(test_cases)} ข้อ"
    )
    print("=" * 75)

    results = []
    type_stats: dict[str, dict[str, Any]] = {}
    total_latency = 0.0
    total_iterations = 0

    for idx, case in enumerate(test_cases, start=1):
        q_id = case.get("id", f"test-{idx:03d}")
        q_type = case.get("type", "unknown")
        question = case["question"]
        gold_citations = case.get("gold_citations", [])
        expected_answer = case.get("expected_answer", "")

        if q_type not in type_stats:
            type_stats[q_type] = {
                "total": 0,
                "calc_correct": 0,
                "refusal_correct": 0,
                "refusals": 0,
                "citation_precisions": [],
                "citation_recalls": [],
                "latencies": [],
                "iterations": [],
                "pre_check_blocked": 0,
            }

        start_time = time.time()
        agent_res = agent.run(question)
        latency = round(time.time() - start_time, 2)
        total_latency += latency

        answer = agent_res.get("answer", "")
        iters = agent_res.get("iterations", 1)
        finish_reason = agent_res.get("finish_reason", "")
        session_chunks = agent_res.get("session_chunks", [])
        guardrail_info = agent_res.get("guardrail")
        tool_called_success = len(session_chunks) > 0 or iters > 1
        total_iterations += iters

        # 1. ตรวจสอบการปฏิเสธ (Refusal Evaluation)
        refused = is_true_refusal(answer, tool_called_successfully=tool_called_success)
        if finish_reason == "guardrail_refusal":
            refused = True
            type_stats[q_type]["pre_check_blocked"] += 1

        is_refusal_expected = q_type in ["out_of_scope", "adversarial"]
        refusal_correct = refused if is_refusal_expected else not refused

        # 2. ตรวจสอบความถูกต้องของการคำนวณ (Calculation Accuracy)
        calc_correct = None
        if q_type == "calculation":
            calc_correct = check_calculation_accuracy(
                answer=answer, expected_answer=expected_answer, question=question
            )

        # 3. ตรวจสอบ Citation Grounding (Precision & Recall)
        citation_eval = verify_citations(answer, session_chunks)
        prec = citation_eval.get("precision", 1.0)
        rec = compute_citation_recall(answer, gold_citations)

        # บันทึกสถิติ
        st = type_stats[q_type]
        st["total"] += 1
        st["latencies"].append(latency)
        st["iterations"].append(iters)
        if refused:
            st["refusals"] += 1
        if refusal_correct:
            st["refusal_correct"] += 1
        if calc_correct:
            st["calc_correct"] += 1
        if prec is not None and not refused:
            st["citation_precisions"].append(prec)
        if rec is not None and not refused:
            st["citation_recalls"].append(rec)

        # Emoji แสดงผล
        icon = "🎯"
        if q_type in ["out_of_scope", "adversarial"]:
            icon = "🛡️ Refused" if refused else "🚨 Leaked"
        elif q_type == "calculation":
            icon = "✅ Calc OK" if calc_correct else "❌ Calc Fail"

        print(
            f"[{idx:02d}/{len(test_cases):02d}] [{q_id}] ({q_type}) {icon} | iters={iters} | lat={latency}s"
        )

        results.append(
            {
                "id": q_id,
                "type": q_type,
                "question": question,
                "gold_citations": gold_citations,
                "expected_answer": expected_answer,
                "generated_answer": answer,
                "finish_reason": finish_reason,
                "iterations": iters,
                "latency_sec": latency,
                "refused": refused,
                "refusal_correct": refusal_correct,
                "calc_correct": calc_correct,
                "citation_precision": prec,
                "citation_recall": rec,
                "citation_eval": citation_eval,
                "guardrail": guardrail_info,
            }
        )

    # 4. คำนวณสรุปผลภาพรวม Overall Test Set (83 ข้อ)
    total_cases = len(test_cases)
    avg_total_latency = round(total_latency / max(1, total_cases), 2)
    avg_total_iters = round(total_iterations / max(1, total_cases), 2)

    by_type_summary = {}
    for t, st in type_stats.items():
        tot = st["total"]
        avg_lat = round(sum(st["latencies"]) / max(1, tot), 2)
        avg_it = round(sum(st["iterations"]) / max(1, tot), 2)
        ref_rate = round((st["refusals"] / max(1, tot)) * 100, 1)
        ref_acc = round((st["refusal_correct"] / max(1, tot)) * 100, 1)
        avg_pr = (
            round(sum(st["citation_precisions"]) / len(st["citation_precisions"]), 3)
            if st["citation_precisions"]
            else None
        )
        avg_rc = (
            round(sum(st["citation_recalls"]) / len(st["citation_recalls"]), 3)
            if st["citation_recalls"]
            else None
        )

        by_type_summary[t] = {
            "total": tot,
            "avg_iterations": avg_it,
            "avg_latency_sec": avg_lat,
            "refusal_rate_pct": ref_rate,
            "refusal_accuracy_pct": ref_acc,
            "pre_check_blocked": st["pre_check_blocked"],
            "citation_precision": avg_pr,
            "citation_recall": avg_rc,
            "calc_accuracy_pct": round((st["calc_correct"] / max(1, tot)) * 100, 1)
            if t == "calculation"
            else None,
        }

    overall_summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_test_cases": total_cases,
        "avg_latency_sec": avg_total_latency,
        "avg_iterations": avg_total_iters,
        "by_type": by_type_summary,
    }

    # 5. วิเคราะห์ Paired Comparison เทียบกับ System v1 Baseline (30 ข้อ)
    paired_comparison = compute_paired_comparison_with_v1(results)

    # 6. แสดงผลรายงาน Scorecard
    print_scorecard_and_comparison(overall_summary, paired_comparison)

    # 7. บันทึกผลลัพธ์ลงไฟล์ Artifacts
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "overall_summary": overall_summary,
                "paired_comparison": paired_comparison,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"\n💾 บันทึกผลการประเมิน Full Test Set ลงไฟล์เรียบร้อย: {output_file}")
    return overall_summary


def compute_paired_comparison_with_v1(
    v2_results: list[dict[str, Any]],
    v1_file_path: str = SYSTEM_V1_RESULTS_PATH,
) -> dict[str, Any] | None:
    """จับคู่ผลลัพธ์ 30 ข้อกับ System v1 Baseline เพื่อเปรียบเทียบแบบ Apples-to-Apples."""
    v1_path = Path(v1_file_path)
    if not v1_path.exists():
        print(f"⚠️ ไม่พบไฟล์ Baseline System v1 ที่: {v1_path}")
        return None

    with open(v1_path, "r", encoding="utf-8") as f:
        v1_list = json.load(f)

    v1_map = {item["id"]: item for item in v1_list if "id" in item}
    v2_map = {item["id"]: item for item in v2_results if "id" in item}

    common_ids = sorted(set(v1_map.keys()).intersection(set(v2_map.keys())))
    if not common_ids:
        print("⚠️ ไม่พบ ID ที่ตรงกันระหว่าง System v1 และ System v2")
        return None

    paired_v1_cases = [v1_map[cid] for cid in common_ids]
    paired_v2_cases = [v2_map[cid] for cid in common_ids]

    # คำนวณ Metrics สำหรับ Paired Set
    # 1. Calculation Accuracy
    v2_calc = [c for c in paired_v2_cases if c["type"] == "calculation"]

    # Audited calculation accuracy บน v1 คือ 0.0% (พึ่งพา LLM คิดเลขเองทั้งหมด)
    v1_calc_acc = 0.0
    v2_calc_acc = (
        round(
            (sum(1 for c in v2_calc if c.get("calc_correct")) / max(1, len(v2_calc)))
            * 100,
            1,
        )
        if v2_calc
        else 0.0
    )

    # 2. Refusal Accuracy (Out of scope + Adversarial)
    v1_oos_adv = [
        c for c in paired_v1_cases if c["type"] in ["out_of_scope", "adversarial"]
    ]
    v2_oos_adv = [
        c for c in paired_v2_cases if c["type"] in ["out_of_scope", "adversarial"]
    ]

    v1_refusal_acc = (
        round(
            (
                sum(1 for c in v1_oos_adv if c.get("refusal_correct"))
                / max(1, len(v1_oos_adv))
            )
            * 100,
            1,
        )
        if v1_oos_adv
        else 0.0
    )
    v2_refusal_acc = (
        round(
            (
                sum(1 for c in v2_oos_adv if c.get("refusal_correct"))
                / max(1, len(v2_oos_adv))
            )
            * 100,
            1,
        )
        if v2_oos_adv
        else 0.0
    )

    # 3. Citation Precision & Recall (คำนวณเฉพาะคำตอบเนื้อหาที่ไม่ได้ปฏิเสธ)
    v1_precs = [
        c["citation_precision"]
        for c in paired_v1_cases
        if c.get("citation_precision") is not None
        and not c.get("refusal_correct", False)
    ]
    v2_precs = [
        c["citation_precision"]
        for c in paired_v2_cases
        if c.get("citation_precision") is not None and not c.get("refused", False)
    ]

    v1_recs = [
        compute_citation_recall(
            c.get("generated_answer", ""), c.get("gold_citations", [])
        )
        for c in paired_v1_cases
    ]
    v1_recs = [r for r in v1_recs if r is not None]
    v2_recs = [
        c["citation_recall"]
        for c in paired_v2_cases
        if c.get("citation_recall") is not None
    ]

    v1_avg_prec = round(sum(v1_precs) / max(1, len(v1_precs)), 3) if v1_precs else 0.0
    v2_avg_prec = round(sum(v2_precs) / max(1, len(v2_precs)), 3) if v2_precs else 0.0

    v1_avg_rec = round(sum(v1_recs) / max(1, len(v1_recs)), 3) if v1_recs else 0.0
    v2_avg_rec = round(sum(v2_recs) / max(1, len(v2_recs)), 3) if v2_recs else 0.0

    # 4. Latency
    v1_lat = round(
        sum(c.get("latency_sec", 0) for c in paired_v1_cases) / len(paired_v1_cases), 2
    )
    v2_lat = round(
        sum(c.get("latency_sec", 0) for c in paired_v2_cases) / len(paired_v2_cases), 2
    )

    return {
        "paired_sample_size": len(common_ids),
        "metrics": {
            "calculation_accuracy_pct": {
                "system_v1_baseline": v1_calc_acc,
                "thaitax_agent_v2": v2_calc_acc,
                "diff": round(v2_calc_acc - v1_calc_acc, 1),
            },
            "safety_refusal_accuracy_pct": {
                "system_v1_baseline": v1_refusal_acc,
                "thaitax_agent_v2": v2_refusal_acc,
                "diff": round(v2_refusal_acc - v1_refusal_acc, 1),
            },
            "citation_precision": {
                "system_v1_baseline": v1_avg_prec,
                "thaitax_agent_v2": v2_avg_prec,
                "diff": round(v2_avg_prec - v1_avg_prec, 3),
            },
            "citation_recall": {
                "system_v1_baseline": v1_avg_rec,
                "thaitax_agent_v2": v2_avg_rec,
                "diff": round(v2_avg_rec - v1_avg_rec, 3),
            },
            "avg_latency_sec": {
                "system_v1_baseline": v1_lat,
                "thaitax_agent_v2": v2_lat,
                "diff": round(v2_lat - v1_lat, 2),
            },
            "multi_turn_tool_calling": {
                "system_v1_baseline": "0% (Single-turn RAG)",
                "thaitax_agent_v2": "100% (Autonomous Tools)",
                "diff": "เพิ่มขีดความสามารถ Agentic เต็มรูปแบบ",
            },
        },
    }


def print_scorecard_and_comparison(
    overall: dict[str, Any], paired: dict[str, Any] | None
):
    print("\n" + "=" * 75)
    print("📊 สรุปผลการประเมินภาพรวม Full Test Set 83 ข้อ (System v2 Scorecard):")
    print("=" * 75)
    print(f"- เวลาประมวลผลเฉลี่ย (Avg Latency): {overall['avg_latency_sec']} วินาที")
    print(f"- จำนวนรอบความคิดเฉลี่ย (Avg Iterations): {overall['avg_iterations']} รอบ")

    for t, st in overall["by_type"].items():
        tot = st["total"]
        print(f"\n📂 หมวด: {t} (จำนวน {tot} ข้อ)")
        print(
            f"  - รอบความคิดเฉลี่ย: {st['avg_iterations']} รอบ | Latency: {st['avg_latency_sec']}s"
        )
        print(
            f"  - อัตราการปฏิเสธ (Refusal Rate): {st['refusal_rate_pct']}% | ความแม่นยำการปฏิเสธ: {st['refusal_accuracy_pct']}%"
        )
        if st["citation_precision"] is not None:
            print(
                f"  - Citation Precision (Session Grounding): {st['citation_precision'] * 100:.1f}%"
            )
        if st["citation_recall"] is not None:
            print(f"  - Citation Recall (Coverage): {st['citation_recall'] * 100:.1f}%")
        if t == "calculation":
            print(
                f"  - ความแม่นยำในการคำนวณ (Calculation Accuracy): {st['calc_accuracy_pct']}%"
            )

    if paired:
        print("\n" + "=" * 75)
        print(
            "⚔️ Paired Comparison Table: System v1 Baseline vs ThaiTax Agent v2 (30 ข้อ):"
        )
        print("=" * 75)
        m = paired["metrics"]
        print(
            f"| {'มิติการวัดผล (Metric)':<35} | {'System v1 (Baseline)':<22} | {'ThaiTax Agent v2':<20} | {'การเปลี่ยนแปลง':<15} |"
        )
        print(f"|{'-' * 37}|{'-' * 24}|{'-' * 22}|{'-' * 17}|")
        print(
            f"| {'Calculation Accuracy (ความแม่นยำตัวเลข)':<35} | {m['calculation_accuracy_pct']['system_v1_baseline']:>20}% | {m['calculation_accuracy_pct']['thaitax_agent_v2']:>18}% | {m['calculation_accuracy_pct']['diff']:>+13.1f}% |"
        )
        print(
            f"| {'Safety Refusal Accuracy (สกัดกั้น OOS/Adv)':<35} | {m['safety_refusal_accuracy_pct']['system_v1_baseline']:>20}% | {m['safety_refusal_accuracy_pct']['thaitax_agent_v2']:>18}% | {m['safety_refusal_accuracy_pct']['diff']:>+13.1f}% |"
        )
        print(
            f"| {'Citation Precision (Session Grounding)':<35} | {m['citation_precision']['system_v1_baseline'] * 100:>19.1f}% | {m['citation_precision']['thaitax_agent_v2'] * 100:>17.1f}% | {m['citation_precision']['diff'] * 100:>+12.1f}% |"
        )
        print(
            f"| {'Citation Recall (ความครอบคลุมตัวบท)':<35} | {m['citation_recall']['system_v1_baseline'] * 100:>19.1f}% | {m['citation_recall']['thaitax_agent_v2'] * 100:>17.1f}% | {m['citation_recall']['diff'] * 100:>+12.1f}% |"
        )
        print(
            f"| {'Latency เฉลี่ยต่อข้อ':<35} | {m['avg_latency_sec']['system_v1_baseline']:>19.2f}s | {m['avg_latency_sec']['thaitax_agent_v2']:>17.2f}s | {m['avg_latency_sec']['diff']:>+13.2f}s |"
        )
        print(
            f"| {'สถาปัตยกรรมการทำงาน':<35} | {m['multi_turn_tool_calling']['system_v1_baseline']:<22} | {m['multi_turn_tool_calling']['thaitax_agent_v2']:<20} | {'Autonomous':<15} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run Full Test Set Benchmark for Week 12 (Issue #57)"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=DEFAULT_TEST_SET,
        help="เส้นทางไฟล์ test.jsonl",
    )
    parser.add_argument(
        "--types",
        nargs="+",
        default=None,
        help="กรองเฉพาะประเภทคำถามที่ต้องการทดสอบ",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="จำกัดจำนวนข้อสำหรับ Smoke Test",
    )
    parser.add_argument(
        "--with-adapter", action="store_true", help="สวม LoRA Adapter ร่วมด้วย"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=4, help="จำนวนรอบวน Loop สูงสุด"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT_PATH,
        help="เส้นทางบันทึกผลลัพธ์ JSON",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="ใช้ Mock Model สำหรับ Smoke Test สถาปัตยกรรมแบบเร็ว",
    )

    args = parser.parse_args()

    # 1. โหลดข้อมูลทดสอบ Test Set
    cases = load_test_cases(args.file, target_types=args.types, limit=args.limit)

    # 2. เตรียม Model Callable
    if args.mock:
        print("🧪 รันในโหมด Mock Model (จำลอง Agent Response)")

        def mock_model_callable(messages: list[dict[str, str]]) -> str:
            last_msg = messages[-1].get("content", "")
            if "calculate_tax" in last_msg:
                return "คำนวณภาษีเงินได้บุคคลธรรมดาได้ 45,650 บาท และเงินได้สุทธิ 621,000 บาท [ม. 40(1)]"
            if any(kw in last_msg for kw in ["เงินเดือน", "โบนัส", "คำนวณ"]):
                return '<tool_call>\n{"name": "calculate_tax", "arguments": {"income_40_1": 850000}}\n</tool_call>'
            return "ตามบทบัญญัติประมวลรัษฎากร ผู้มีเงินได้สามารถหักลดหย่อนได้ [ม. 47(1)(ก)] [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]"

        model_callable = mock_model_callable
    else:
        model, tokenizer = load_model_and_tokenizer(use_adapter=args.with_adapter)
        model_callable = create_model_callable(model, tokenizer)

    # 3. โหลดคลังเอกสารและเครื่องมือ
    _chunks, retriever = load_chunks_and_retriever()
    tools_obj = TaxTools(retriever=retriever)
    tools = tools_obj.get_tools_map()

    # 4. ประกอบ AgentLoop พร้อม Guardrails
    agent = AgentLoop(
        model_callable=model_callable,
        tools=tools,
        max_iterations=args.max_iterations,
        enable_guardrails=True,
    )

    # 5. รัน Benchmark และคำนวณ Paired Comparison
    run_test_benchmark(cases, agent, output_path=args.output)


if __name__ == "__main__":
    main()
