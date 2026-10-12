# DEC-004: กลยุทธ์การสร้าง Synthetic Data สำหรับ Fine-tuning

- **สถานะ:** Accepted
- **วันที่:** 2026-10-12
- **ผู้มีส่วนร่วม:** ผู้พัฒนา

## 1. บริบท (Context)
ในสัปดาห์ที่ 8 (Phase 3: Generation & Model) ระบบต้องการชุดข้อมูลสังเคราะห์ (Synthetic Instruction Data) เพื่อเตรียมป้อนเข้ากระบวนการ QLoRA Fine-tuning ในสัปดาห์ที่ 9 โดยมีเป้าหมายหลักในการสอน **พฤติกรรม (Behavior)** ของโมเดล ได้แก่ การอ้างอิงมาตราที่ถูกต้อง การปฏิเสธเมื่อไม่มีข้อมูล และการตอบด้วยภาษาทางการกระชับ

## 2. ทางเลือกที่พิจารณา (Options Considered)
### 2.1 โมเดลตั้งต้น (Teacher Model)
1. **OpenAI (GPT-4o, GPT-4o-mini):** คุณภาพสูง แต่ Terms of Service ระบุห้ามนำ output ไปพัฒนาโมเดลที่แข่งขัน
2. **Google Gemini API:** ใช้งานสะดวก แต่อาจมีข้อจำกัดเรื่องการนำไปเทรนโมเดลอื่นเพื่อเผยแพร่ภายนอก
3. **Qwen 2.5 72B Instruct (ตัวเลือกที่เลือก):** Open-weight โมเดลที่มีความสามารถภาษาไทยสูงมาก และสัญญาอนุญาต (Apache 2.0 / Qwen License) อนุญาตให้นำ output ไปใช้พัฒนาโมเดลอื่นได้อย่างถูกต้องตามลิขสิทธิ์

### 2.2 โครงสร้างข้อมูล (Dataset Schema)
1. **Alpaca Format (`instruction`, `input`, `output`):** โครงสร้างดั้งเดิม แต่ปรับใช้กับ System Prompt และ Multi-turn ได้ยากกว่า
2. **ShareGPT / ChatML (`messages`) (ตัวเลือกที่เลือก):** โครงสร้างมาตรฐานสากล สอดคล้องกับ Jinja Chat Template ของโมเดลสมัยใหม่และเข้ากับ RAG pipeline ที่พัฒนาไว้ในสัปดาห์ที่ 7

## 3. การตัดสินใจ (Decision)
1. เลือกใช้ **Qwen 2.5 72B Instruct** เป็น Teacher Model
2. ใช้โครงสร้างแบบ **ShareGPT / ChatML Format** พร้อม metadata
3. มุ่งเน้นการสร้างตัวอย่างเพื่อสอน 3 พฤติกรรม:
   - Citation-grounded answering (อ้างอิง `[ม. XX]`) สัดส่วน ~70%
   - Strict refusal เมื่อบริบทไม่พอ สัดส่วน ~30%
   - ภาษาทางการและกระชับ

## 4. ผลที่ตามมาและแนวทางรับมือ (Consequences & Mitigations)
1. **Data Leakage:** ต้องเขียนระบบกรองไม่ให้ Chunk/ข้อสอบที่ใช้เจน ซ้ำซ้อนกับ `dev.jsonl` และ `test.jsonl`
2. **Provider & Credentials:** ต้องเตรียม API Key (เช่น OpenRouter / Groq) ใน `.env` สำหรับเรียกใช้งาน
3. **Human Audit:** ต้องสุ่มตรวจทานด้วยตนเอง $\ge 100$ ข้อ ก่อนนำไป Fine-tune ในสัปดาห์ที่ 9
