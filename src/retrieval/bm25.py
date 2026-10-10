import pickle
import re
from pathlib import Path
from typing import Any

from pythainlp import word_tokenize
from rank_bm25 import BM25Plus

from src.chunking.schema import Chunk


def tokenize_text(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    tokenized = word_tokenize(text, engine="newmm")
    cleaned_text = [w for w in tokenized if w.strip()]

    return cleaned_text


class BM25Retriever:
    def __init__(self):
        self.bm25: BM25Plus | None = None
        self.chunks: list[Chunk] = []

    def index_chunks(self, chunks: list[Chunk]):
        self.chunks = chunks
        tokenized_corpus = [tokenize_text(c.text) for c in chunks]
        self.bm25 = BM25Plus(tokenized_corpus)

    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        if self.bm25 is None:
            raise ValueError(
                "BM25 index ยังไม่ได้ถูกสร้างหรือโหลด กรุณาเรียก index_chunks() หรือ load() ก่อน"
            )

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        # 1. คำนวณคะแนน BM25 ของทุกเอกสาร
        scores = self.bm25.get_scores(query_tokens)

        # 2. คัดเฉพาะ index ที่มีคะแนนมากกว่า 0 เท่านั้น
        positive_indices = [i for i, s in enumerate(scores) if s > 0]

        # 3. จัดอันดับหา Top-K (เรียงคะแนนจากมากไปน้อย)
        top_indices = sorted(positive_indices, key=lambda i: scores[i], reverse=True)[
            :limit
        ]

        # 3. ประกอบผลลัพธ์ให้ตรงกับ schema ของ QdrantVectorStore.search
        results = []
        for idx in top_indices:
            chunk = self.chunks[idx]
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "score": float(scores[idx]),
                    "text": chunk.text,
                    "metadata": chunk.metadata.model_dump(),
                }
            )

        return results

    def save(self, filepath: str | Path):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)

    @classmethod
    def load(cls, filepath: str | Path) -> "BM25Retriever":
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"ไม่พบไฟล์ index ที่: {path}")

        with path.open("rb") as f:
            data = pickle.load(f)

        instance = cls()
        instance.bm25 = data["bm25"]
        instance.chunks = data["chunks"]
        return instance
