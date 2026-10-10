# DEC-003: การเลือก Vector Database สำหรับระบบ Dense Retrieval

- **สถานะ:** Accepted
- **วันที่:** 2026-10-09
- **ผู้มีส่วนร่วม:** ผู้พัฒนา

## 1. บริบท (Context)
ในสัปดาห์ที่ 5 (Phase 2: Retrieval) ระบบต้องการ Vector Database เพื่อจัดเก็บ Dense Vector Embeddings ของ Chunks ทางภาษี (145+ รายการ) พร้อมคุณสมบัติต่อไปนี้:
1. รองรับการคำนวณ Approximate Nearest Neighbors (ANN) ด้วยอัลกอริทึมอย่าง HNSW
2. รองรับ **Metadata / Payload Filtering** ขั้นสูง (เช่น กรองตาม `article_no`, `tax_year`, `doc_type`) ซึ่งจำเป็นอย่างยิ่งสำหรับโดเมนกฎหมายภาษี
3. สามารถรันแบบ **Embedded / Local-first** ได้โดยตรง เพื่อความง่ายในการพัฒนาบนเครื่อง Local (RTX 3060) และการรัน Unit Tests/Smoke Tests ใน CI บน GitHub Actions โดยไม่ต้องมี Overhead ของการเปิด Container ภายนอก

## 2. ทางเลือกที่พิจารณา (Options Considered)

1. **Qdrant (ตัวเลือกที่เลือก):**
   - *ข้อดี:*
     - เขียนด้วย Rust ทำงานได้รวดเร็วและประหยัดทรัพยากร
     - รองรับ Payload-based filtering ที่ทรงพลังมาก (Filter ได้ตรงๆ ก่อนหรือระหว่าง HNSW search)
     - มี Python Client (`qdrant-client`) ที่รองรับโหมด In-memory (`:memory:`) และ Local Path Storage ได้ทันทีโดยไม่ต้องรัน Docker ในช่วงทดสอบ และมี Docker image พร้อมใช้ในระดับ Production
   - *ข้อจำกัด:* ต้องเรียนรู้ Query API เฉพาะของ Qdrant

2. **pgvector (PostgreSQL):**
   - *ข้อดี:* ทำงานร่วมกับฐานข้อมูล Relational แบบดั้งเดิม (ACID transaction ครบถ้วน)
   - *ข้อจำกัด:* การติดตั้ง Local และ CI บน GitHub Actions ต้องรัน Service Container ของ PostgreSQL ตลอดเวลา เพิ่มความซับซ้อนให้กับ Pipeline การทดสอบ

3. **Chroma:**
   - *ข้อดี:* เซ็ตอัปง่ายมาก โค้ดน้อย
   - *ข้อจำกัด:* ประสิทธิภาพและการกรอง Metadata แบบซับซ้อนในระยะยาว รวมถึงการนำขึ้น Production ยังสู้ Qdrant ไม่ได้

## 3. การตัดสินใจ (Decision)
เลือก **Qdrant** เป็น Vector Database หลักของโปรเจกต์ ThaiTax Assistant
- **ช่วงพัฒนาและทดสอบ (Dev / CI):** ใช้งานผ่าน `QdrantClient(path="...")` หรือ In-memory เพื่อความคล่องตัวและรวดเร็ว
- **ช่วง Production (สัปดาห์ที่ 13):** ย้ายไปรันผ่าน Docker Container ร่วมกับ FastAPI

## 4. ผลที่ตามมาและแนวทางรับมือ (Consequences & Mitigations)
1. **การจัดการโฟลเดอร์เก็บข้อมูล:**
   - ไฟล์ Vector Index ในเครื่องจะถูกเก็บไว้ที่ `data/processed/qdrant/` ซึ่งต้องเพิ่มเข้าไปใน `.gitignore` เพื่อไม่ให้ commit เวกเตอร์ขนาดใหญ่เข้า Git
2. **การทดสอบใน CI:**
   - Unit Test และ Smoke Test จะใช้โหมด In-memory (`:memory:`) เพื่อให้รันได้รวดเร็วและไม่กระทบโควตานาทีของ GitHub Actions
