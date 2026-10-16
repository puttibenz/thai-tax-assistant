import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.chunking.schema import Chunk
from src.retrieval.embedder import DenseEmbedder
from src.retrieval.vector_store import QdrantVectorStore

MDOELS = [
    "BAAI/bge-m3",
    "intfloat/multilingual-e5-base",
]


def load_chunks(file_path: str | Path = "data/processed/chunks.jsonl") -> list[Chunk]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์: {path}")

    chunks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                chunks.append(Chunk.model_validate_json(line_str))

    return chunks


def load_eval_set(file_path: str | Path = "data/eval/dev_v0.jsonl") -> list[dict]:
    path = Path(file_path)
    cases = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str:
                cases.append(json.loads(line_str))

    return cases


def check_match(gold_citations: list[str], hit: dict) -> bool:
    if not gold_citations:
        return False

    metadata = hit.get("metadata", {})
    art_no = str(metadata.get("article_no") or "").strip()
    para_no = str(metadata.get("paragraph_no") or "").strip()
    text = hit.get("text", "")

    for citation in gold_citations:
        # 1. ข้อความมาตราเต็มๆ ปรากฏใน text (เช่น "มาตรา 40(1)" หรือ "มาตรา 42 ทวิ")
        if citation in text:
            return True

        # 2. แกะเลขมาตราและอนุมาตราจาก citation เช่น "มาตรา 40(1)" -> gold_art="40", gold_para="1"
        match = re.search(
            r"มาตรา\s*([0-9]+(?:\s*(?:ทวิ|ตรี|จัตวา|เบญจ|ฉ|สัตต|อัฐ|นว))?)(?:\(([^)]+)\))?",
            citation,
        )
        if match:
            gold_art = match.group(1).strip()
            gold_para = match.group(2).strip() if match.group(2) else None

            # ตรวจสอบว่า article_no ตรงกันหรือไม่
            if art_no and art_no.replace(" ", "") == gold_art.replace(" ", ""):
                if gold_para:
                    # ถ้าโจทย์ระบุอนุมาตรา ต้องตรงทั้ง paragraph_no หรือมี "(X)" ใน text
                    if para_no == gold_para or f"({gold_para})" in text:
                        return True
                else:
                    return True

            # กรณี Chunk ไม่มี metadata: ตรวจจับ "มาตรา <เลข>" แบบเจาะจง (ไม่เอาตัวเลขลอยๆ)
            exact_pattern = rf"มาตรา\s*{re.escape(gold_art)}"
            if re.search(exact_pattern, text) and (
                not gold_para or f"({gold_para})" in text
            ):
                return True

    return False


def benchmark_model(
    model_name: str, chunks: list[Chunk], eval_cases: list[dict]
) -> dict:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("\n========================================================")
    print(f"🚀 กำลังทดสอบโมเดล: {model_name}")
    print("========================================================")

    embedder = DenseEmbedder(model_name=model_name)
    store = QdrantVectorStore(
        collection_name=f"bench_{model_name.replace('/', '_')}",
        in_memory=True,
    )

    # 2. ทำ Indexing (แปลง Chunks เป็น Vectors แล้วบันทึกลง Qdrant)
    print(f"📦 กำลัง Indexing {len(chunks)} chunks...")
    t_start = time.perf_counter()
    chunk_texts = [c.text for c in chunks]
    vectors = embedder.embed_documents(chunk_texts)
    store.create_collection(vector_size=embedder.dimension, recreate=True)
    store.upsert_chunks(chunks, vectors)
    index_time = time.perf_counter() - t_start
    print(f"✅ Indexing เสร็จสิ้นใน {index_time:.2f} วินาที")

    # 3. คัดเฉพาะคำถามที่มี gold_citations (สำหรับวัดผล Retrieval)
    lookup_cases = [c for c in eval_cases if c.get("gold_citations")]
    total_queries = len(lookup_cases)
    hits_at_3 = 0
    hits_at_5 = 0
    rr_scores = []
    latencies = []
    failures = []

    # 4. รันค้นหาทีละคำถาม
    for case in lookup_cases:
        q_start = time.perf_counter()
        q_vec = embedder.embed_query(case["question"])
        hits = store.search(q_vec, limit=5)
        latencies.append((time.perf_counter() - q_start) * 1000)  # แปลงเป็น ms

        # หาอันดับแรกที่ตรง (สำหรับคิด MRR)
        first_hit_rank = 0
        for rank, hit in enumerate(hits, start=1):
            if check_match(case["gold_citations"], hit):
                first_hit_rank = rank
                break

        # ตรวจสอบ Recall@3 และ Recall@5
        is_hit_3 = 1 <= first_hit_rank <= 3
        is_hit_5 = 1 <= first_hit_rank <= 5
        if is_hit_3:
            hits_at_3 += 1
        if is_hit_5:
            hits_at_5 += 1
        rr_scores.append(1.0 / first_hit_rank if first_hit_rank > 0 else 0.0)

        # บันทึกข้อที่ค้นหาไม่เจอ (สำหรับทำ Error Analysis)
        if not is_hit_5:
            failures.append(
                {
                    "id": case["id"],
                    "question": case["question"],
                    "gold": case["gold_citations"],
                    "top_retrieved": [h["chunk_id"] for h in hits[:3]],
                }
            )

    # 5. สรุปคะแนน
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**2)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "model_name": model_name,
        "recall_at_3": hits_at_3 / total_queries if total_queries else 0.0,
        "recall_at_5": hits_at_5 / total_queries if total_queries else 0.0,
        "mrr": sum(rr_scores) / total_queries if total_queries else 0.0,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "peak_vram_mb": peak_vram,
        "failures": failures,
    }


def main():
    models_to_test = [
        "BAAI/bge-m3",
        "intfloat/multilingual-e5-base",
    ]

    chunks = load_chunks("data/processed/chunks.jsonl")
    eval_cases = load_eval_set("data/eval/dev_v0.jsonl")

    results = []
    for model_name in models_to_test:
        res = benchmark_model(model_name, chunks, eval_cases)
        results.append(res)

    # พิมพ์ตารางเปรียบเทียบ (Markdown Format สำหรับนำไปวางใน EXP-004)
    print("\n" + "=" * 65)
    print("📊 สรุปผลการทดลอง EXP-004: EMBEDDING BENCHMARK")
    print("=" * 65)
    print(
        f"| {'Model':<30} | {'Recall@3':<10} | {'Recall@5':<10} | {'MRR':<8} | {'Latency (ms)':<12} | {'VRAM (MB)':<10} |"
    )
    print(f"|{'-' * 32}|{'-' * 12}|{'-' * 12}|{'-' * 10}|{'-' * 14}|{'-' * 12}|")
    for r in results:
        print(
            f"| {r['model_name']:<30} | {r['recall_at_3'] * 100:>8.1f}% | {r['recall_at_5'] * 100:>8.1f}% | {r['mrr']:>8.3f} | {r['avg_latency_ms']:>12.2f} | {r['peak_vram_mb']:>10.1f} |"
        )
    print("=" * 65)

    # แสดง Failure Cases ของโมเดลที่ดีที่สุด
    best_res = max(results, key=lambda x: x["recall_at_5"])
    print(
        f"\n⚠️ ตัวอย่างข้อที่ค้นหาไม่เจอของโมเดล ({best_res['model_name']}) จำนวน {len(best_res['failures'])} ข้อ:"
    )
    for f in best_res["failures"]:
        print(
            f" - [{f['id']}] {f['question']} (ต้องการ: {f['gold']}) -> ได้: {f['top_retrieved']}"
        )


if __name__ == "__main__":
    main()
