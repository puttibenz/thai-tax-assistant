import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.benchmark_embedding import check_match, load_chunks, load_eval_set
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embedder import DenseEmbedder
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.vector_store import QdrantVectorStore


def evaluate_retriever(name: str, search_fn, eval_cases: list[dict]) -> dict:
    """ประเมินความแม่นยำและ Latency ของระบบค้นหาที่กำหนด"""
    lookup_cases = [c for c in eval_cases if c.get("gold_citations")]
    total = len(lookup_cases)
    hits_at_3 = 0
    hits_at_5 = 0
    rr_scores = []
    latencies = []

    for case in lookup_cases:
        t0 = time.perf_counter()
        hits = search_fn(case["question"])
        latencies.append((time.perf_counter() - t0) * 1000)

        first_rank = 0
        for rank, hit in enumerate(hits, start=1):
            if check_match(case["gold_citations"], hit):
                first_rank = rank
                break

        if 1 <= first_rank <= 3:
            hits_at_3 += 1
        if 1 <= first_rank <= 5:
            hits_at_5 += 1
        rr_scores.append(1.0 / first_rank if first_rank > 0 else 0.0)

    return {
        "name": name,
        "recall_at_3": (hits_at_3 / total) * 100 if total else 0.0,
        "recall_at_5": (hits_at_5 / total) * 100 if total else 0.0,
        "mrr": sum(rr_scores) / total if total else 0.0,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }


def main():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("📦 กำลังโหลด Chunks และชุดทดสอบ...")
    chunks = load_chunks("data/processed/chunks.jsonl")
    eval_cases = load_eval_set("data/eval/dev_v0.jsonl")

    # 1. เตรียมระบบ Dense (BGE-M3 + Qdrant In-Memory)
    print("🔹 กำลังสร้าง Dense Index...")
    dense_embedder = DenseEmbedder(model_name="BAAI/bge-m3")
    dense_store = QdrantVectorStore(collection_name="bench_hybrid", in_memory=True)
    dense_store.create_collection(vector_size=dense_embedder.dimension, recreate=True)
    dense_vectors = dense_embedder.embed_documents([c.text for c in chunks])
    dense_store.upsert_chunks(chunks, dense_vectors)

    # 2. เตรียมระบบ Sparse (BM25)
    print("🔹 กำลังสร้าง BM25 Index...")
    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)

    # 3. เตรียมระบบ Hybrid และ Reranker
    hybrid = HybridRetriever(
        dense_store=dense_store,
        dense_embedder=dense_embedder,
        bm25_retriever=bm25,
        rrf_k=60,
    )
    reranker = Reranker(model_name="BAAI/bge-reranker-v2-m3")

    # 4. นิยาม Search Function ของทั้ง 4 ระบบ
    systems = [
        (
            "1. Dense Only (BGE-M3)",
            lambda q: dense_store.search(dense_embedder.embed_query(q), limit=5),
        ),
        (
            "2. BM25 Only",
            lambda q: bm25.search(q, limit=5),
        ),
        (
            "3. Hybrid (Dense + BM25)",
            lambda q: hybrid.search(q, limit=5),
        ),
        (
            "4. Full Pipeline (Hybrid + Rerank)",
            lambda q: reranker.rerank(q, hybrid.search(q, limit=15), limit=5),
        ),
    ]

    # 5. รันประเมินผล Ablation Study
    print("\n🚀 กำลังรัน Ablation Study บน dev_v0...")
    results = []
    for name, fn in systems:
        res = evaluate_retriever(name, fn, eval_cases)
        results.append(res)

    # 6. พิมพ์ตารางผลลัพธ์ Ablation Study
    print("\n" + "=" * 75)
    print("📊 สรุปผลการทดลอง EXP-005: RETRIEVAL ABLATION STUDY")
    print("=" * 75)
    print(
        f"| {'System Configuration':<32} | {'Recall@3':<10} | {'Recall@5':<10} | {'MRR':<8} | {'Latency (ms)':<12} |"
    )
    print(f"|{'-' * 34}|{'-' * 12}|{'-' * 12}|{'-' * 10}|{'-' * 14}|")
    for r in results:
        print(
            f"| {r['name']:<32} | {r['recall_at_3']:>8.1f}% | {r['recall_at_5']:>8.1f}% | {r['mrr']:>8.3f} | {r['avg_latency_ms']:>12.2f} |"
        )
    print("=" * 75)

    # 7. เจาะลึกทดสอบ 3 Stress Test Queries จาก Week 5
    print("\n🔍 ตรวจสอบ 3 คำถาม Stress Test ที่เคยพังใน Week 5:")
    stress_queries = [
        ("Exact Keyword", "มาตรา 41 วรรคสอง"),
        ("Boilerplate Noise", "เงินได้สุทธิ 400,000 บาท อยู่ในฐานภาษีอัตรากี่เปอร์เซ็นต์"),
        (
            "Vocab Mismatch",
            "ขายของออนไลน์บน Shopee Lazada เข้าข่ายเงินได้ประเภทไหน หักค่าใช้จ่ายเหมาได้กี่เปอร์เซ็นต์",
        ),
    ]

    for category, q in stress_queries:
        print(f"\n📌 [{category}] คำถาม: '{q}'")
        for sys_name, sys_fn in systems:
            top_hit = sys_fn(q)[:1]
            if top_hit:
                hit = top_hit[0]
                print(
                    f"   -> {sys_name:<28} : Top-1 = [{hit['chunk_id']}] (Score: {hit['score']:.4f})"
                )
            else:
                print(f"   -> {sys_name:<28} : ไม่พบผลลัพธ์")

    if torch.cuda.is_available():
        peak_vram = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"\n⚡ Peak VRAM Used: {peak_vram:.2f} MB")


if __name__ == "__main__":
    main()
