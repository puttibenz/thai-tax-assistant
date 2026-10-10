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
