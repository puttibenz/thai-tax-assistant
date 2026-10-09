import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType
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
