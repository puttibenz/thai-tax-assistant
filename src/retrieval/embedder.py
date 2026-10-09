from typing import List
import torch
from sentence_transformers import SentenceTransformer


class DenseEmbedder:
    """
    คลาสสำหรับจัดการ Dense Embedding รองรับ BGE-M3 และ Multilingual-E5
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", device: str | None = None):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        self.is_e5 = "e5" in model_name.lower()
        self._dimension = self.model.get_embedding_dimension()

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        prepared_texts = [f"passage: {t}" for t in texts] if self.is_e5 else texts

        embeddings = self.model.encode(
            prepared_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        prepared_query = f"query: {query}" if self.is_e5 else query

        embeddings = self.model.encode(
            prepared_query,
            normalize_embeddings=True,
        )
        return embeddings.tolist()
