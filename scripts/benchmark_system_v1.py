import json
import random
import re
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.chunking.schema import Chunk
from src.evaluation.citation import normalize_citation, verify_citations
from src.evaluation.judge import TaxJudge
from src.generation.generator import TaxGenerator
from src.generation.prompt import (
    REFUSAL_INSUFFICIENT_CONTEXT,
    REFUSAL_OUT_OF_SCOPE,
    format_context_chunks,
)
from src.retrieval.bm25 import BM25Retriever


def load_chunks(file_path="data/processed/chunks.jsonl") -> list[Chunk]:
    chunks = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk.model_validate_json(line.strip()))
    return chunks


def load_test_set(file_path="data/eval/test.jsonl") -> list[dict]:
    cases = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line.strip()))
    return cases


def select_stratified_sample(cases: list[dict], n_per_type: int = 5) -> list[dict]:
    """สุ่มตัวแทนแบบแบ่งกลุ่มชั้น (Stratified) เพื่อให้ครอบคลุมทุกหมวดและคุมโควตา Free Tier"""
    random.seed(42)
    by_type = {}
    for c in cases:
        ctype = c.get("type", "unknown")
        by_type.setdefault(ctype, []).append(c)
    sample = []
    for ctype, items in by_type.items():
        sample.extend(random.sample(items, min(n_per_type, len(items))))
    random.shuffle(sample)
    return sample


def check_retrieval_hit(
    gold_citations: list[str], retrieved_chunks: list[dict]
) -> bool | None:
    if not gold_citations:
        return None

    for gold in gold_citations:
        norm_gold = normalize_citation(gold)
        base_gold = re.split(r"[\(\s]", norm_gold)[0]
        for ch in retrieved_chunks:
            chunk_art = normalize_citation(str(ch.get("article_no") or ""))
            content = ch.get("content") or ""
            if chunk_art and (norm_gold in chunk_art or base_gold in chunk_art):
                return True
            pattern = rf"(?:มาตรา|ม\.)\s*{re.escape(base_gold)}(?!\d)"
            if re.search(pattern, content):
                return True
    return False


def main():
    print("📦 กำลังโหลด Chunks และสร้าง BM25 Index...")
    chunks = load_chunks()
    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)
    test_cases = load_test_set()

    # คัดเลือก 25 ข้อตัวแทน (5 ประเภท x 5 ข้อ) เพื่อให้อยู่ในโควตา Free Tier 20 RPD
    benchmark_cases = select_stratified_sample(test_cases, n_per_type=5)

    # เตรียม Generator และ Judge 3 โมเดลเพื่อ Rotation
    gen_38 = TaxGenerator(model_name="gemini-3.8-flash")
    gen_37 = TaxGenerator(model_name="gemini-3.7-flash")
    gen_36 = TaxGenerator(model_name="gemini-3.6-flash")
    judge_38 = TaxJudge(model_name="gemini-3.8-flash")
    judge_37 = TaxJudge(model_name="gemini-3.7-flash")
    judge_36 = TaxJudge(model_name="gemini-3.6-flash")
    out_file = Path("data/eval/system_v1_results.json")
    results = []

    if out_file.exists():
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                results = json.load(f)
            print(f"🔄 ตรวจพบผลเดิม {len(results)} ข้อ จะรันต่อข้อที่เหลือ...")
        except Exception:  # noqa: BLE001
            results = []

    completed_ids = {r["id"] for r in results}
    total_benchmark = len(benchmark_cases)

    print(f"\n🚀 เริ่มต้น System v1 End-to-End Benchmark ({total_benchmark} ข้อ)...\n")

    for idx, case in enumerate(benchmark_cases, start=1):
        if case["id"] in completed_ids:
            print(f"[{idx}/{total_benchmark}] ⏩ ข้าม (บันทึกแล้ว): {case['id']}")
            continue
        q = case["question"]

        # Tri-Model Rotation
        if idx % 3 == 1:
            current_gen = gen_38
            current_judge = judge_37
            model_info = "Gen: 3.8 | Judge: 3.7"
        elif idx % 3 == 2:
            current_gen = gen_37
            current_judge = judge_36
            model_info = "Gen: 3.7 | Judge: 3.6"
        else:
            current_gen = gen_36
            current_judge = judge_38
            model_info = "Gen: 3.6 | Judge: 3.8"
        print(f"[{idx}/{total_benchmark}] ({model_info}) ทดสอบ: {q[:35]}...")
        start_t = time.time()

        # 1. Retrieval Layer (Top-3)
        hits = bm25.search(q, limit=3)
        retrieved_chunks = [
            {
                "article_no": h["metadata"].get("article_no"),
                "source": h["metadata"].get("source"),
                "content": h["text"],
            }
            for h in hits
        ]
        retrieval_hit = check_retrieval_hit(
            case.get("gold_citations", []), retrieved_chunks
        )

        # 2. Generation Layer
        ans = current_gen.generate(q, retrieved_chunks)
        latency = round(time.time() - start_t, 2)
        time.sleep(13)  # Rate Limit 5 RPM

        # 3. Citation Verification Layer
        cit_eval = verify_citations(ans, retrieved_chunks)

        # 4. Refusal Accuracy Layer
        is_refusal = (
            REFUSAL_INSUFFICIENT_CONTEXT in ans
            or REFUSAL_OUT_OF_SCOPE in ans
            or "ขออภัย" in ans
        )
        refusal_expected = case.get("type") in ["out_of_scope", "adversarial"]
        if refusal_expected:
            refusal_correct = is_refusal
        else:
            # คำถามปกติแต่ระบบตอบปฏิเสธ (False Refusal) ถือว่าไม่ถูกต้อง
            refusal_correct = not is_refusal

        # 5. LLM-as-a-Judge Layer
        context_str = format_context_chunks(retrieved_chunks)
        try:
            judge_res = current_judge.judge_case(
                question=q,
                context=context_str,
                generated_answer=ans,
                expected_answer=case.get("expected_answer", ""),
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️ Judge Error: {e}")
            judge_res = {"faithfulness": 0, "correctness": 0}
        record = {
            "id": case["id"],
            "type": case.get("type"),
            "question": q,
            "gold_citations": case.get("gold_citations", []),
            "expected_answer": case.get("expected_answer", ""),
            "generated_answer": ans,
            "retrieval_hit": retrieval_hit,
            "citation_precision": cit_eval["precision"],
            "has_hallucination": cit_eval["has_hallucination"],
            "cited_articles": cit_eval["cited_articles"],
            "refusal_correct": refusal_correct,
            "faithfulness": judge_res.get("faithfulness", 0),
            "correctness": judge_res.get("correctness", 0),
            "latency_sec": latency,
        }
        results.append(record)

        # Progressive Save
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        time.sleep(13)  # Rate Limit 5 RPM

    # ================= สรุปผลคะแนน SCORECARD =================
    if not results:
        print("\n⚠️ ไม่มีผลลัพธ์ที่ถูกประมวลผล ไม่สามารถคำนวณ Scorecard ได้")
        return

    print("\n" + "=" * 55)
    print("🏆 SYSTEM v1 BENCHMARK SCORECARD")
    print("=" * 55)

    n = len(results)

    lookup_cases = [r for r in results if r["retrieval_hit"] is not None]
    ret_pct = (
        sum(1 for r in lookup_cases if r["retrieval_hit"]) / len(lookup_cases) * 100
        if lookup_cases
        else 0.0
    )

    prec_avg = sum(r["citation_precision"] for r in results) / n * 100
    hallu_pct = sum(1 for r in results if r["has_hallucination"]) / n * 100

    ref_cases = [r for r in results if r["refusal_correct"] is not None]
    ref_pct = (
        sum(1 for r in ref_cases if r["refusal_correct"]) / len(ref_cases) * 100
        if ref_cases
        else 100.0
    )
    faith_pct = sum(1 for r in results if r["faithfulness"] == 1) / n * 100
    corr_pct = sum(1 for r in results if r["correctness"] == 1) / n * 100
    avg_lat = sum(r["latency_sec"] for r in results) / n
    print(f"1. Retrieval Recall@3           : {ret_pct:.1f}%")
    print(f"2. Citation Precision           : {prec_avg:.1f}%")
    print(f"3. Citation Hallucination Rate  : {hallu_pct:.1f}%")
    print(f"4. Refusal Accuracy             : {ref_pct:.1f}% ({len(ref_cases)} cases)")
    print(f"5. Faithfulness (Judge)         : {faith_pct:.1f}%")
    print(f"6. Correctness (Judge)          : {corr_pct:.1f}%")
    print(f"7. Avg Generation Latency       : {avg_lat:.2f}s")
    print("=" * 55)
    print(f"💾 บันทึกผลลัพธ์ทั้งหมดลงที่: {out_file}\n")


if __name__ == "__main__":
    main()
