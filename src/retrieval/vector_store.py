import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, Filter, PointStruct, VectorParams

from src.chunking.schema import Chunk


class QdrantVectorStore:
    def __init__(
        self,
        collection_name: str = "thai_tax_statutes",
        storage_path: str | Path | None = "data/processed/qdrant",
        in_memory: bool = False,
    ):
        self.collection_name = collection_name

        if in_memory:
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(path=str(storage_path))

    def create_collection(self, vector_size: int, recreate: bool = False):
        exists = self.client.collection_exists(self.collection_name)

        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def upsert_chunks(
        self, chunks: list[Chunk], embeddings: list[list[float]], batch_size: int = 64
    ):
        points = []
        for chunk, vector in zip(chunks, embeddings):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))

            payload = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "metadata": chunk.metadata.model_dump(),
            }

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
            )

        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(collection_name=self.collection_name, points=batch)

    def search(
        self,
        query_vector: list[float],
        limit: int = 5,
        query_filter: Filter | None = None,
    ) -> list[dict[str, Any]]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            query_filter=query_filter,
        )

        results = []
        for hit in response.points:
            payload = hit.payload or {}
            results.append(
                {
                    "chunk_id": payload.get("chunk_id", ""),
                    "score": hit.score,
                    "text": payload.get("text", ""),
                    "metadata": payload.get("metadata", {}),
                }
            )

        return results
