import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest.mock import MagicMock, patch

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType
from src.retrieval.embedder import DenseEmbedder
from src.retrieval.vector_store import QdrantVectorStore


def test_vector_store_in_memory_flow():
    # 1. จำลอง Store ใน Memory (4 มิติ)
    store = QdrantVectorStore(collection_name="test_col", in_memory=True)
    store.create_collection(vector_size=4, recreate=True)

    # 2. จำลอง Chunks 2 ชิ้น
    chunks = [
        Chunk(
            chunk_id="test-art-40",
            text="มาตรา 40 เงินได้พึงประเมิน",
            metadata=ChunkMetadata(
                source="test.html",
                doc_type=DocumentType.STATUTE,
                article_no="40",
            ),
        ),
        Chunk(
            chunk_id="test-art-42",
            text="มาตรา 42 เงินได้ที่ได้รับยกเว้น",
            metadata=ChunkMetadata(
                source="test.html",
                doc_type=DocumentType.STATUTE,
                article_no="42",
            ),
        ),
    ]

    # เวกเตอร์จำลอง 4D (ชิ้นแรกชี้ไปแกน X, ชิ้นสองชี้ไปแกน Y)
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]

    # 3. ทดสอบ Upsert
    store.upsert_chunks(chunks, vectors)

    # 4. ทดสอบ Search: คำค้นชี้ไปทางมาตรา 40 (แกน X)
    query_vector = [0.95, 0.05, 0.0, 0.0]
    results = store.search(query_vector, limit=1)

    # ตรวจสอบว่าได้ผลลัพธ์ 1 ชิ้นและตรงกับมาตรา 40
    assert len(results) == 1
    assert results[0]["chunk_id"] == "test-art-40"
    assert results[0]["metadata"]["article_no"] == "40"
    assert results[0]["score"] > 0.9

    # 5. ทดสอบ limit=2 ต้องได้ 2 ชิ้น (ยืนยันว่า loop ไม่หลุดก่อนเวลา)
    results_all = store.search(query_vector, limit=2)
    assert len(results_all) == 2
    assert results_all[0]["chunk_id"] == "test-art-40"
    assert results_all[1]["chunk_id"] == "test-art-42"


def test_dense_embedder_prefix_and_dimension():
    with patch("src.retrieval.embedder.SentenceTransformer") as mock_st_cls:
        mock_model = MagicMock()
        mock_model.get_embedding_dimension.return_value = 768
        mock_st_cls.return_value = mock_model
        # 1. ทดสอบ E5 Model: ต้องตั้ง is_e5 = True และเติม prefix "passage: " / "query: "
        embedder_e5 = DenseEmbedder(model_name="intfloat/multilingual-e5-base")
        assert embedder_e5.is_e5 is True
        assert embedder_e5.dimension == 768
        mock_model.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 768])
        embedder_e5.embed_documents(["ข้อความทดสอบ"])
        mock_model.encode.assert_called_with(
            ["passage: ข้อความทดสอบ"],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        mock_model.encode.return_value = MagicMock(tolist=lambda: [0.1] * 768)
        embedder_e5.embed_query("คำถามทดสอบ")
        mock_model.encode.assert_called_with(
            "query: คำถามทดสอบ",
            normalize_embeddings=True,
        )
        # 2. ทดสอบ BGE-M3 (Non-E5): ต้องไม่เติม prefix ใดๆ
        embedder_bge = DenseEmbedder(model_name="BAAI/bge-m3")
        assert embedder_bge.is_e5 is False
        embedder_bge.embed_documents(["ข้อความทดสอบ"])
        mock_model.encode.assert_called_with(
            ["ข้อความทดสอบ"],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
