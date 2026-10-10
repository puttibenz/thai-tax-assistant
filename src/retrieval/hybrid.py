from typing import Any

from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embedder import DenseEmbedder
from src.retrieval.vector_store import QdrantVectorStore


class HybridRetriever:
    def __init__(
        self,
        dense_store: QdrantVectorStore,
        dense_embedder: DenseEmbedder,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
    ):
        self.dense_store = dense_store
        self.dense_embedder = dense_embedder
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k

    def _build_qdrant_filter(
        self, tax_year: int | None = None, status: str | None = None
    ) -> Filter | None:
        conditions = []
        if tax_year is not None:
            conditions.append(
                FieldCondition(
                    key="metadata.tax_year", match=MatchValue(value=tax_year)
                )
            )

        if status is not None:
            conditions.append(
                FieldCondition(key="metadata.status", match=MatchValue(value=status))
            )

        return Filter(must=conditions) if conditions else None

    def search(
        self,
        query: str,
        limit: int = 5,
        tax_year: int | None = 2568,
        status: str | None = "active",
        candidate_pool_size: int = 20,
    ) -> list[dict[str, Any]]:
        candidate_k = max(limit * 3, candidate_pool_size)

        # Dense Search
        query_vector = self.dense_embedder.embed_query(query)
        q_filter = self._build_qdrant_filter(tax_year=tax_year, status=status)
        dense_hits = self.dense_store.search(
            query_vector=query_vector,
            limit=candidate_k,
            query_filter=q_filter,
        )

        # Sparse Search
        raw_bm25_hits = self.bm25_retriever.search(query, limit=candidate_k * 2)
        bm25_hits = []
        for hit in raw_bm25_hits:
            meta = hit.get("metadata", {})
            if tax_year is not None and meta.get("tax_year") != tax_year:
                continue
            if status is not None and meta.get("status") != status:
                continue
            bm25_hits.append(hit)
            if len(bm25_hits) >= candidate_k:
                break

        # RRF
        fused_scores: dict[str, float] = {}
        chunk_data: dict[str, dict[str, Any]] = {}

        # คิดคะแนนจากอันดับของ Dense
        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank))
            chunk_data[cid] = hit

        # คิดคะแนนจากอันดับของ BM25
        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit["chunk_id"]
            fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (self.rrf_k + rank))
            if cid not in chunk_data:
                chunk_data[cid] = hit

        # 4. เรียงลำดับตามคะแนน RRF จากมากไปน้อย
        sorted_chunk_ids = sorted(
            fused_scores.keys(),
            key=lambda cid: fused_scores[cid],
            reverse=True,
        )

        # 5. จัดเตรียมผลลัพธ์ Top-limit
        results = []
        for cid in sorted_chunk_ids[:limit]:
            item = dict(chunk_data[cid])
            item["score"] = fused_scores[cid]  # อัปเดต score ให้เป็นคะแนน RRF
            results.append(item)
        return results
