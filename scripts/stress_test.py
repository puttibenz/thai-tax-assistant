import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.benchmark_embedding import load_chunks
from src.retrieval.embedder import DenseEmbedder
from src.retrieval.vector_store import QdrantVectorStore

QUERIES = [
    "ทำงานฟรีแลนซ์ รับจ้างทั่วไป ไม่ใช่วิชาชีพ หักค่าใช้จ่ายเหมาได้เท่าไหร่",
    "ขายของออนไลน์บน Shopee Lazada เข้าข่ายเงินได้ประเภทไหน หักค่าใช้จ่ายเหมาได้กี่เปอร์เซ็นต์",
    "ได้รับมรดกเป็นเงินสด 50 ล้านบาท ต้องเอามาคำนวณเสียภาษีเงินได้บุคคลธรรมดาไหม",
    "เงินได้สุทธิ 400,000 บาท อยู่ในฐานภาษีอัตรากี่เปอร์เซ็นต์",
    "เงินปันผลหุ้นในตลาดหลักทรัพย์ ขอเครดิตภาษีเงินปันผลได้เท่าไหร่",
    "คนไทยไปทำงานต่างประเทศ แล้วโอนเงินกลับเข้าไทยในปี 2568 ต้องเสียภาษีหรือไม่",
    "ภ.ง.ด. 90 กับ ภ.ง.ด. 91 ต่างกันอย่างไร ใครต้องยื่นแบบไหน",
    "มาตรา 41 วรรคสอง",
    "เบี้ยประกันชีวิตของตัวเอง หักลดหย่อนภาษีได้สูงสุดไม่เกินกี่บาท",
    "ดอกเบี้ยเงินฝากธนาคาร ถูกหักภาษี ณ ที่จ่ายเท่าไหร่",
]


def main():
    chunks = load_chunks("data/processed/chunks.jsonl")
    embedder = DenseEmbedder("BAAI/bge-m3")
    store = QdrantVectorStore(collection_name="stress_test", in_memory=True)

    print("Index chunks to Qdrant")
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.create_collection(vector_size=embedder.dimension, recreate=True)
    store.upsert_chunks(chunks, vectors)

    print("\n" + "=" * 70)
    print("🔍 ผลการค้นหา 10 STRESS TEST QUERIES (BGE-M3)")
    print("=" * 70)
    for idx, q in enumerate(QUERIES, 1):
        q_vec = embedder.embed_query(q)
        hits = store.search(q_vec, limit=3)
        print(f"\n[{idx}] คำถาม: '{q}'")
        for rank, h in enumerate(hits, 1):
            title = h.get("metadata", {}).get("title") or h["chunk_id"]
            print(
                f"   อันดับ {rank} (Score: {h['score']:.4f}) -> ID: {h['chunk_id']} | {title[:60]}"
            )


if __name__ == "__main__":
    main()
