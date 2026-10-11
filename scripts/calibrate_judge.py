import json
import random
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from src.chunking.schema import Chunk
from src.evaluation.judge import TaxJudge
from src.generation.generator import TaxGenerator
from src.generation.prompt import format_context_chunks
from src.retrieval.bm25 import BM25Retriever


def load_chunks(file_path="data/processed/chunks.jsonl") -> list[Chunk]:
    chunks = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(Chunk.model_validate_json(line.strip()))
    return chunks


def load_dev_set(file_path="data/eval/dev.jsonl") -> list[dict]:
    cases = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line.strip()))
    return cases


def main():
    random.seed(42)
    dev_cases = load_dev_set()
    sample_cases = random.sample(dev_cases, 30)

    print("📦 กำลังโหลด Chunks และสร้าง BM25 Index...")
    chunks = load_chunks()
    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)

    # เตรียม instance ของ Generator และ Judge ตามแต่ละโมเดล
    gen_38 = TaxGenerator(model_name="gemini-3.8-flash")
    gen_37 = TaxGenerator(model_name="gemini-3.7-flash")
    gen_lite = TaxGenerator(model_name="gemini-3.6-flash")

    judge_38 = TaxJudge(model_name="gemini-3.8-flash")
    judge_37 = TaxJudge(model_name="gemini-3.7-flash")
    judge_lite = TaxJudge(model_name="gemini-3.6-flash")

    out_file = Path("data/eval/calibration_30.json")
    results = []
    if out_file.exists():
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                results = json.load(f)
            print(f"🔄 ตรวจพบผลลัพธ์เดิม {len(results)} ข้อ จะข้ามและรันต่อข้อที่เหลือ...")
        except Exception:  # noqa: BLE001
            results = []

    completed_ids = {r["id"] for r in results}

    print("\n🚀 เริ่มต้น Calibration 30 ข้อ (Tri-Model Rotation บน Free" " Tier)...\n")

    for idx, case in enumerate(sample_cases, start=1):
        if case["id"] in completed_ids:
            print(f"[{idx}/30] ⏩ ข้าม (บันทึกไว้แล้ว): {case['id']}")
            continue
        q = case["question"]

        # เลือกโมเดลตามช่วงข้อเพื่อกระจายโควตา 20 RPD ไม่ให้ชน
        if idx <= 10:
            current_gen = gen_38
            current_judge = judge_37
            pair_name = "Gen: 3.8 Flash | Judge: 3.7 Flash"
        elif idx <= 20:
            current_gen = gen_37
            current_judge = judge_lite
            pair_name = "Gen: 3.7 Flash | Judge: 3.6 Flash"
        else:
            current_gen = gen_lite
            current_judge = judge_38
            pair_name = "Gen: 3.6 Flash | Judge: 3.8 Flash"

        print(f"[{idx}/30] ({pair_name}) กำลังทดสอบ: {q[:35]}...")

        # 1. ค้นหาเอกสาร
        hits = bm25.search(q, limit=3)
        retrieved_chunks = [
            {
                "article_no": h["metadata"].get("article_no"),
                "source": h["metadata"].get("source"),
                "content": h["text"],
            }
            for h in hits
        ]

        # 2. Generator ตอบ
        ans = current_gen.generate(q, retrieved_chunks)
        time.sleep(13)  # เว้นระยะ 13 วิ คุมไม่ให้เกิน 5 RPM

        # 3. Judge ประเมิน
        context_str = format_context_chunks(retrieved_chunks)
        try:
            evaluation = current_judge.judge_case(
                question=q,
                context=context_str,
                generated_answer=ans,
                expected_answer=case.get("expected_answer", ""),
            )
        except Exception as e:  # noqa: BLE001
            print(f"  ⚠️ Judge Error: {e}")
            evaluation = {}

        record = {
            "id": case["id"],
            "type": case.get("type"),
            "question": q,
            "generated_answer": ans,
            "expected_answer": case.get("expected_answer", ""),
            "judge_faithfulness": evaluation.get("faithfulness", 0),
            "judge_faithfulness_reason": evaluation.get("faithfulness_reason", ""),
            "judge_correctness": evaluation.get("correctness", 0),
            "judge_correctness_reason": evaluation.get("correctness_reason", ""),
            "human_faithfulness": evaluation.get("faithfulness", 0),
            "human_correctness": evaluation.get("correctness", 0),
        }
        results.append(record)

        # เซฟผลลงไฟล์ทันทีทุกข้อ
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        time.sleep(13)  # เว้นระยะ 13 วิ ก่อนเริ่มข้อถัดไป

    print(f"\n🎉 บันทึกผลสำเร็จครบทั้ง 30 ข้อที่: {out_file}")


if __name__ == "__main__":
    main()
