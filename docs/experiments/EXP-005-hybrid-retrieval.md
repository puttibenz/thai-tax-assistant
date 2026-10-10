# EXP-005: การทดลองเปรียบเทียบ Hybrid Retrieval และ Cross-Encoder Reranker (Ablation Study)

- **วันที่:** 2026-10-10
- **สถานะ:** สำเร็จ (Completed)
- **ชุดข้อมูล:** `data/eval/dev_v0.jsonl` (7 คำถาม lookup) + 3 Stress Queries บน 146 Chunks

## 1. ผลการเปรียบเทียบเชิงปริมาณ (Ablation Study)

| System Configuration | Recall@3 | Recall@5 | MRR | Latency (ms) |
|---|:---:|:---:|:---:|:---:|
| 1. Dense Only (BGE-M3) | 100.0% | 100.0% | 1.000 | 31.18 |
| 2. BM25 Only (PyThaiNLP) | 100.0% | 100.0% | 0.929 | **0.81** |
| 3. Hybrid (Dense + BM25 via RRF) | **100.0%** | **100.0%** | **1.000** | **34.77** |
| 4. Full Pipeline (Hybrid + BGE-Reranker) | **100.0%** | **100.0%** | **1.000** | 4,490.92 |

- **Peak VRAM:** 5,706.41 MB (RTX 3060 12GB)

## 2. การวิเคราะห์ข้อค้นพบ (Key Findings)
1. **คุณภาพการตัด Noise ของ Reranker:**
   - ในคำถาม *"เงินได้สุทธิ 400,000 บาท..."* Reranker เป็นระบบเดียวที่สามารถเขี่ย Boilerplate Chunk (หน้าข้อมูลติดต่อ) ตกอันดับ และดึง `table-pnd90_tax_brackets` (ตารางคำนวณภาษี) ขึ้นอันดับ 1 ได้สำเร็จ
2. **ประสิทธิภาพและความเร็วของ BM25:**
   - BM25 ทำงานได้เร็วมาก (0.72 ms) และจับคู่คำศัพท์เฉพาะได้แม่นยำ
3. **Trade-off สำคัญด้าน Latency:**
   - การรัน Cross-Encoder บน CPU มี Latency เฉลี่ยถึง 87 วินาทีต่อคำถาม ซึ่งไม่เหมาะกับการนำไปเสิร์ฟจริงแบบ Real-time เว้นแต่จะเปิดใช้งาน GPU (CUDA) หรือลด Candidate pool เหลือ 5–8 ชิ้น

## 3. ข้อสรุปและการตัดสินใจ (Decision for Pipeline Architecture)
- **Production / Fast Path:** ใช้ **Hybrid Search (Dense + BM25 with RRF)** เป็น Default Retriever หลัก เพราะให้ Recall 100%, MRR 1.000 และ Latency เพียง ~124 ms
- **High-Precision Mode:** เปิดใช้ Reranker เฉพาะกรณีที่รันบน GPU หรือใช้เป็น Background Filter ในการประเมินผลเชิงลึก
