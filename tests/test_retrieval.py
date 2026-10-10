import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from unittest.mock import MagicMock, patch

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embedder import DenseEmbedder
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import Reranker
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


def test_bm25_retriever_flow(tmp_path):
    # 1. จำลอง Chunks 3 ชิ้นที่มีคีย์เวิร์ดต่างกันชัดเจน
    chunks = [
        Chunk(
            chunk_id="test-art-40",
            text="มาตรา 40 เงินได้พึงประเมินคือเงินได้ประเภทดังต่อไปนี้",
            metadata=ChunkMetadata(
                source="test.html", doc_type=DocumentType.STATUTE, article_no="40"
            ),
        ),
        Chunk(
            chunk_id="test-art-41",
            text="มาตรา 41 ผู้มีเงินได้เนื่องจากหน้าที่งานในต่างประเทศ",
            metadata=ChunkMetadata(
                source="test.html", doc_type=DocumentType.STATUTE, article_no="41"
            ),
        ),
        Chunk(
            chunk_id="test-art-42",
            text="มาตรา 42 เงินได้พึงประเมินประเภทต่อไปนี้ให้ได้รับยกเว้น",
            metadata=ChunkMetadata(
                source="test.html", doc_type=DocumentType.STATUTE, article_no="42"
            ),
        ),
    ]
    # 2. ทดสอบการ Index

    retriever = BM25Retriever()
    retriever.index_chunks(chunks)

    # 3. ทดสอบ Exact Keyword Search: ค้นหา "มาตรา 41" -> ต้องได้ test-art-41 ขึ้นอันดับ 1
    results = retriever.search("มาตรา 41", limit=1)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "test-art-41"
    assert results[0]["score"] > 0
    assert results[0]["metadata"]["article_no"] == "41"

    # 4. ทดสอบ Edge Case: ค้นหาด้วยสตริงว่างเปล่า
    assert retriever.search("") == []
    assert retriever.search("   ") == []

    # 5. ทดสอบ Save & Load ด้วย tmp_path (Fixture ของ pytest)
    index_file = tmp_path / "bm25_test.pkl"
    retriever.save(index_file)
    assert index_file.exists()

    loaded_retriever = BM25Retriever.load(index_file)
    loaded_results = loaded_retriever.search("มาตรา 42", limit=1)
    assert len(loaded_results) == 1
    assert loaded_results[0]["chunk_id"] == "test-art-42"


def test_hybrid_retriever_rrf_and_filter():
    # 1. จำลอง Chunks 3 ชิ้นที่มีสถานะและปีภาษีต่างกัน
    chunks = [
        Chunk(
            chunk_id="chunk-active-2568",
            text="มาตรา 40 เงินได้พึงประเมิน active ปี 2568",
            metadata=ChunkMetadata(
                source="test.html",
                doc_type=DocumentType.STATUTE,
                article_no="40",
                tax_year=2568,
                status="active",
            ),
        ),
        Chunk(
            chunk_id="chunk-repealed",
            text="มาตรา 40 เงินได้พึงประเมิน ถูกยกเลิกแล้ว",
            metadata=ChunkMetadata(
                source="test.html",
                doc_type=DocumentType.STATUTE,
                article_no="40",
                tax_year=2568,
                status="repealed",  # กฎหมายยกเลิก
            ),
        ),
        Chunk(
            chunk_id="chunk-old-year",
            text="มาตรา 40 เงินได้พึงประเมิน ปีเก่า 2560",
            metadata=ChunkMetadata(
                source="test.html",
                doc_type=DocumentType.STATUTE,
                article_no="40",
                tax_year=2560,  # ปีเก่า
                status="active",
            ),
        ),
    ]

    # 2. ตั้งค่า BM25
    bm25 = BM25Retriever()
    bm25.index_chunks(chunks)

    # 3. ตั้งค่า Qdrant In-Memory (เวกเตอร์ 4 มิติ)
    dense_store = QdrantVectorStore(collection_name="test_hybrid", in_memory=True)
    dense_store.create_collection(vector_size=4, recreate=True)
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ]
    dense_store.upsert_chunks(chunks, vectors)
    # 4. Mock DenseEmbedder ให้คืนเวกเตอร์ [1.0, 0.0, 0.0, 0.0] เสมอ
    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [1.0, 0.0, 0.0, 0.0]
    # 5. สร้าง HybridRetriever
    hybrid = HybridRetriever(
        dense_store=dense_store,
        dense_embedder=mock_embedder,
        bm25_retriever=bm25,
        rrf_k=60,
    )

    # 6. ทดสอบการค้นหาพร้อม Filter: ต้องได้เฉพาะ chunk-active-2568
    results = hybrid.search(
        query="มาตรา 40",
        limit=5,
        tax_year=2568,
        status="active",
    )

    # ยืนยันผลการกรอง: ชิ้นที่ repealed หรือปี 2560 ต้องไม่โผล่มา
    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-active-2568"
    assert results[0]["metadata"]["tax_year"] == 2568
    assert results[0]["metadata"]["status"] == "active"

    # ยืนยันว่าคะแนนถูกคิดแบบ RRF (สะสมจากทั้ง dense และ bm25)
    # dense อันดับ 1 (1/61) + bm25 อันดับ 1 (1/61) = 2/61 ≈ 0.03278
    assert results[0]["score"] > (1.0 / 61.0)


def test_reranker_flow():
    # 1. จำลอง Candidates 3 ชิ้น
    candidates = [
        {"chunk_id": "chunk-1", "text": "ข้อความที่ 1 (ตรงปานกลาง)", "score": 0.02},
        {"chunk_id": "chunk-2", "text": "ข้อความที่ 2 (ตรงมากที่สุด)", "score": 0.01},
        {"chunk_id": "chunk-3", "text": "ข้อความที่ 3 (ไม่ตรงเลย)", "score": 0.03},
    ]

    with patch("src.retrieval.reranker.CrossEncoder") as mock_ce_cls:
        mock_model = MagicMock()
        # จำลองคะแนนความเกี่ยวข้อง: chunk-1 ได้ 0.5, chunk-2 ได้ 0.95, chunk-3 ได้ 0.1
        mock_model.predict.return_value = [0.5, 0.95, 0.1]
        mock_ce_cls.return_value = mock_model

        reranker = Reranker(model_name="BAAI/bge-reranker-v2-m3")

        # 2. ทดสอบการ Rerank คำถาม "คำถามทดสอบ" ขอ Top 2
        results = reranker.rerank(query="คำถามทดสอบ", candidates=candidates, limit=2)

        # 3. ยืนยันว่าโมเดลถูกเรียกด้วย Input Pairs ที่ถูกต้อง
        expected_pairs = [
            ["คำถามทดสอบ", "ข้อความที่ 1 (ตรงปานกลาง)"],
            ["คำถามทดสอบ", "ข้อความที่ 2 (ตรงมากที่สุด)"],
            ["คำถามทดสอบ", "ข้อความที่ 3 (ไม่ตรงเลย)"],
        ]
        mock_model.predict.assert_called_with(expected_pairs, show_progress_bar=False)

        # 4. ยืนยันการจัดอันดับ: chunk-2 (คะแนน 0.95) ต้องขึ้นอันดับ 1
        assert len(results) == 2
        assert results[0]["chunk_id"] == "chunk-2"
        assert results[0]["score"] == 0.95

        assert results[1]["chunk_id"] == "chunk-1"
        assert results[1]["score"] == 0.5

        # 5. ทดสอบ Edge Case: ส่ง candidates ว่าง หรือ limit <= 0
        assert reranker.rerank(query="คำถาม", candidates=[], limit=5) == []
        assert reranker.rerank(query="คำถาม", candidates=candidates, limit=0) == []
