# EXP-004: การเปรียบเทียบ Dense Embedding Models (BGE-M3 vs Multilingual-E5)

- **วันที่:** 2026-10-10
- **สถานะ:** สำเร็จ (Completed)
- **ชุดข้อมูล:** `data/eval/dev_v0.jsonl` (7 คำถาม lookup) บน 146 Chunks (`data/processed/chunks.jsonl`)

## 1. ผลการเปรียบเทียบเชิงปริมาณ (Quantitative Results)

| Model | Recall@3 | Recall@5 | MRR | Latency (ms) | Indexing Time (s) |
|---|:---:|:---:|:---:|:---:|:---:|
| **BAAI/bge-m3** | **100.0%** | **100.0%** | **1.000** | 150.25 | 298.35 |
| **intfloat/multilingual-e5-base** | **100.0%** | **100.0%** | 0.929 | **71.85** | **31.37** |

## 2. ข้อสรุปและการตัดสินใจ (Conclusion & Decision)
1. **คุณภาพการจัดอันดับ (Ranking):** เลือก **`BAAI/bge-m3`** เป็นโมเดลหลักสำหรับการค้นหา Dense Retrieval เนื่องจากให้คะแนน MRR = 1.000 ดันคำตอบที่ถูกต้องขึ้นอันดับ 1 ได้อย่างแม่นยำที่สุด
2. **Trade-off ด้านความเร็ว:** แม้ Multilingual-E5-base จะเร็วกว่า 2 เท่า แต่ความแม่นยำของตัวบทกฎหมายมีความสำคัญสูงสุด จึงยอมรับ Latency ที่ 150 ms ได้

## 3. การวิเคราะห์ข้อผิดพลาดและจุดอ่อนของ Dense Retrieval (Error Analysis)

ทดสอบเพิ่มเติมด้วย 10 คำถามภาษาพูดจริง (Stress Test Queries) พบข้อจำกัดสำคัญ 3 ประการของ Dense Retrieval (BGE-M3):

| ประเภทข้อผิดพลาด | ตัวอย่างคำถาม | สิ่งที่เกิดขึ้นจริง | แนวทางแก้ไขในสัปดาห์ถัดไป (Next Steps) |
|---|---|---|---|
| **1. Exact Keyword Mismatch** | `"มาตรา 41 วรรคสอง"` | ได้คำสั่ง ป.161 ทั้งหมด แต่ไม่พบตัวบทจริง `rd-art-41` ใน Top 3 | แก้ด้วย **BM25 / Sparse Search** ในสัปดาห์ที่ 6 เพื่อดัน Exact Keyword |
| **2. Boilerplate Chunk Interference** | `"เงินได้สุทธิ 400,000 บาท..."` | หน้า 17 (ข้อมูลติดต่อ) ได้คะแนน 0.6360 แซงหน้าตารางภาษีจริง (0.6331) | แก้ด้วย **Reranking (Cross-Encoder)** เพื่อตัด Chunk กวนทิ้ง |
| **3. Vocabulary Mismatch (ภาษาพูด vs กฎหมาย)** | `"ขายของบน Shopee Lazada..."` | หามาตรา 40(8) ไม่เจอ เพราะไม่มีคำว่า Shopee ในตัวบทกฎหมาย | แก้ด้วย **Query Rewriting / Expansion** เชื่อมคำศัพท์ |
