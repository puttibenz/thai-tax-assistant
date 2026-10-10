from typing import Any

import torch
from sentence_transformers import CrossEncoder


class Reranker:
    """
    คลาสสำหรับจัดอันดับเอกสารซ้ำ (Re-ranking) โดยใช้โมเดล Cross-Encoder
    เช่น BAAI/bge-reranker-v2-m3
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CrossEncoder(model_name, device=self.device)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        นำ Candidates (Top-15 หรือ 20) มาคำนวณคะแนน Cross-Attention ร่วมกับ Query
        แล้วจัดเรียงใหม่และตัดเหลือ Top-limit
        """
        if not candidates or limit <= 0:
            return []

        # 1. เตรียม Input Pairs: [[query, doc_text_1], [query, doc_text_2], ...]
        pairs = [[query, c.get("text", "")] for c in candidates]

        # 2. ส่งเข้าโมเดลเพื่อคำนวณคะแนนความเกี่ยวข้อง (Relevance Logits)
        scores = self.model.predict(pairs, show_progress_bar=False)

        # 3. อัปเดตคะแนนใหม่ให้กับ Candidate แต่ละชิ้น
        scored_candidates = []
        for candidate, score in zip(candidates, scores):
            item = dict(candidate)
            item["score"] = float(score)  # แทนที่ด้วย Cross-Encoder score
            scored_candidates.append(item)

        # 4. จัดเรียงคะแนนจากมากไปน้อย (Descending)
        sorted_candidates = sorted(
            scored_candidates,
            key=lambda x: x["score"],
            reverse=True,
        )

        return sorted_candidates[:limit]
