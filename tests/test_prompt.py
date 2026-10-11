import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from src.generation.prompt import (
    REFUSAL_INSUFFICIENT_CONTEXT,
    REFUSAL_OUT_OF_SCOPE,
    SYSTEM_INSTRUCTION,
    build_user_prompt,
    format_context_chunk,
    format_context_chunks,
)


def test_format_context_chunk_normal():
    chunk = {
        "article_no": "ม. 40(1)",
        "source": "ประมวลรัษฎากร",
        "content": "เงินได้เนื่องจากการจ้างแรงงาน",
    }
    result = format_context_chunk(chunk, index=1)

    assert "[เอกสารที่ 1]" in result
    assert "มาตรา: ม. 40(1)" in result
    assert "เงินได้เนื่องจากการจ้างแรงงาน" in result


def test_format_context_chunk_fallback():
    # ทดสอบกรณีไม่มี article_no และไม่มี source
    chunk = {"content": "ข้อความทั่วไป"}
    result = format_context_chunk(chunk, index=2)

    assert "[เอกสารที่ 2]" in result
    assert "ไม่ระบุมาตรา" in result
    assert "ไม่ระบุแหล่งที่มา" in result


def test_format_context_chunk_nested_metadata():
    # ทดสอบกรณี dict ที่มี metadata ซ้อน (output จาก search หรือ schema)
    chunk = {
        "text": "ข้อความจากระบบสืบค้น",
        "metadata": {
            "article_no": "ม. 47",
            "source": "ประมวลรัษฎากร",
        },
    }
    result = format_context_chunk(chunk, index=3)
    assert "[เอกสารที่ 3]" in result
    assert "มาตรา: ม. 47" in result
    assert "ข้อความจากระบบสืบค้น" in result


def test_format_context_chunks_empty():
    result = format_context_chunks([])
    assert result == "(ไม่มีเอกสารอ้างอิงที่เกี่ยวข้อง)"


def test_build_user_prompt_structure_and_type():
    chunks = [{"article_no": "ม. 42", "content": "เงินได้พึงประเมินที่ได้รับยกเว้น"}]
    query = "เงินรางวัลสลากกินแบ่งรัฐบาลต้องเสียภาษีไหม"

    prompt = build_user_prompt(query, chunks)

    # 1. ตรวจสอบว่าคืนค่าเป็น str แท้จริง (ดักบั๊ก set)
    assert isinstance(prompt, str)
    # 2. ตรวจสอบองค์ประกอบใน prompt
    assert "บริบทเอกสารอ้างอิง:" in prompt
    assert "ม. 42" in prompt
    assert f"คำถาม:\n{query}" in prompt


def test_system_instruction_contains_guardrails():
    # ตรวจสอบว่า System Instruction มีข้อกำหนดสำคัญครบถ้วน
    assert "[ม." in SYSTEM_INSTRUCTION
    assert REFUSAL_INSUFFICIENT_CONTEXT in SYSTEM_INSTRUCTION
    assert REFUSAL_OUT_OF_SCOPE in SYSTEM_INSTRUCTION
