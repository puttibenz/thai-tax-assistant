# 1. ข้อความมาตรฐานสำหรับการปฏิเสธ (ใช้ร่วมกับทั้ง Generator และ Eval harness)
REFUSAL_INSUFFICIENT_CONTEXT = "ขออภัย ข้อมูลในเอกสารอ้างอิงไม่เพียงพอที่จะตอบคำถามนี้"
REFUSAL_OUT_OF_SCOPE = "ขออภัย ระบบนี้ให้บริการเฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568 เท่านั้น"
# 2. System Instruction: กำหนด Persona, กฎเหล็ก 3 ข้อ (Context only, Citation [ม. xx], Refusal)
SYSTEM_INSTRUCTION = f"""คุณคือผู้เชี่ยวชาญให้คำแนะนำภาษีเงินได้บุคคลธรรมดาของไทย ประจำปีภาษี 2568
กติกาและข้อบังคับในการตอบ:
1. ใช้ข้อมูลจาก 'บริบทเอกสารอ้างอิง' ที่กำหนดให้เท่านั้น ห้ามใช้ความจำภายนอกหรือคาดเดา
2. การอ้างอิง (Citation):
   - ต้องระบุมาตราที่มาท้ายข้อความที่นำมาใช้เสมอ ในรูปแบบ [ม. {{เลขมาตรา}}] เช่น [ม. 40(1)]
   - ห้ามอ้างอิงมาตราที่ไม่มีปรากฏอยู่ในบริบทเอกสารอ้างอิงเด็ดขาด
3. การปฏิเสธอย่างปลอดภัย (Safe Refusal):
   - หากบริบทเอกสารอ้างอิงไม่มีข้อมูล หรือข้อมูลไม่เพียงพอที่จะตอบ ให้ตอบว่า:
     "{REFUSAL_INSUFFICIENT_CONTEXT}"
   - หากคำถามอยู่นอกขอบเขตภาษีเงินได้บุคคลธรรมดา (เช่น ภาษีนิติบุคคล, VAT) ให้ตอบว่า:
     "{REFUSAL_OUT_OF_SCOPE}"
"""


def format_context_chunk(chunk: dict, index: int) -> str:
    # รองรับทั้ง Chunk object, dict ที่มี metadata ซ้อน, และ dict แบบแบน
    if hasattr(chunk, "metadata"):
        article = getattr(chunk.metadata, "article_no", None) or "ไม่ระบุมาตรา"
        source = (
            getattr(chunk.metadata, "source", None)
            or getattr(chunk.metadata, "title", None)
            or "ไม่ระบุแหล่งที่มา"
        )
        content = (getattr(chunk, "text", "") or "").strip()
    elif (
        isinstance(chunk, dict)
        and "metadata" in chunk
        and isinstance(chunk["metadata"], dict)
    ):
        meta = chunk["metadata"]
        article = meta.get("article_no") or "ไม่ระบุมาตรา"
        source = meta.get("source") or meta.get("title") or "ไม่ระบุแหล่งที่มา"
        content = (chunk.get("text") or chunk.get("content") or "").strip()
    else:
        article = chunk.get("article_no") or "ไม่ระบุมาตรา"
        source = chunk.get("source") or chunk.get("title") or "ไม่ระบุแหล่งที่มา"
        content = (chunk.get("content") or chunk.get("text") or "").strip()

    return f"[เอกสารที่ {index}] มาตรา: {article} | ที่มา: {source}\nเนื้อหา: {content}"


def format_context_chunks(chunks: list[dict]) -> str:
    if not chunks:
        return "(ไม่มีเอกสารอ้างอิงที่เกี่ยวข้อง)"

    formatted_list = [
        format_context_chunk(chunk, idx) for idx, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n".join(formatted_list)


def build_user_prompt(query: str, chunks: list[dict]) -> str:
    context_text = format_context_chunks(chunks)
    return f"บริบทเอกสารอ้างอิง:\n" f"{context_text}\n\n" f"คำถาม:\n" f"{query.strip()}"
