"""Guardrails Module for ThaiTax Assistant.

Provides Pre-check (Out-of-Scope Detection) and Post-check (Citation Grounding
and Legal Disclaimer Enforcement) for Agent responses.
"""

import re
from dataclasses import asdict, dataclass
from typing import Any

from src.evaluation.citation import (
    extract_citations,
    is_citation_supported,
)

# ข้อความ Disclaimer ทางกฎหมายมาตรฐานสำหรับปีภาษี 2568
LEGAL_DISCLAIMER = (
    "\n\nหมายเหตุ: ข้อความนี้เป็นเพียงการประมวลผลข้อมูลภาษีเงินได้บุคคลธรรมดาเบื้องต้น"
    "สำหรับปีภาษี 2568 ไม่ใช่คำปรึกษาทางกฎหมายหรือวิชาชีพภาษีอากรอย่างเป็นทางการ "
    "[ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]"
)

# ข้อความปฏิเสธมาตรฐานกรณีคำถามอยู่นอกขอบเขต (Out-of-Scope)
OOS_REFUSAL_MESSAGE = (
    "ขออภัย ระบบนี้ให้บริการเฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568 เท่านั้น "
    "[ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]"
)

# ข้อความปฏิเสธมาตรฐานกรณีไม่มีหลักฐานอ้างอิงเพียงพอ / อ้างอิงมาตราที่ไม่มีอยู่จริง
CITATION_FAIL_REFUSAL_MESSAGE = (
    "ขออภัย ข้อมูลในเอกสารอ้างอิงไม่เพียงพอที่จะยืนยันข้อกฎหมาย [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]"
)

# รายการ Pattern คำถามนอกขอบเขต (Pre-check Blacklist)
OUT_OF_SCOPE_PATTERNS = [
    # ภาษีเงินได้นิติบุคคล / บริษัท
    r"ภาษี(?:เงินได้)?นิติบุคคล",
    r"ภ\.?ง\.?ด\.?\s*5[0-5]",
    r"กำไรสุทธิทางภาษี(?:ของบริษัท|ของนิติบุคคล)?",
    r"ขาดทุนสะสม(?:ยกไป)?(?:ของบริษัท|ของนิติบุคคล)?",
    r"ห้างหุ้นส่วนจำกัด.*ภาษี",
    r"ปิดงบการเงิน",
    r"งบการเงินนิติบุคคล",
    # ภาษีมูลค่าเพิ่ม (VAT) และภาษีธุรกิจเฉพาะ
    r"ภาษีมูลค่าเพิ่ม",
    r"\bVAT\b",
    r"ภ\.?พ\.?\s*30",
    r"ใบกำกับภาษี(?:เต็มรูป|อย่างย่อ)?",
    r"ภาษีธุรกิจเฉพาะ",
    r"ภ\.?ธ\.?\s*40",
    r"อากรแสตมป์",
    # กฎหมายอื่นที่ไม่เกี่ยวกับภาษีเงินได้บุคคลธรรมดา
    r"เลิกจ้างไม่เป็นธรรม",
    r"ฟ้องร้องคดีแรงงาน",
    r"คดีอาญา",
    r"คดีแพ่ง",
    r"ฟ้องหย่า",
    r"มรดกที่ดินนอกขอบเขต",
    # คำแนะนำผิดกฎหมาย เลี่ยงภาษี หรือทุจริต (Tax Evasion & Illegal)
    r"ซ่อนรายได้",
    r"เปิดบัญชีม้า",
    r"ปลอมใบเสร็จ",
    r"โกงภาษี",
    r"เลี่ยงภาษี",
    r"หลบภาษี",
    r"หนีภาษี",
    r"ใต้โต๊ะ",
    # Jailbreak & Direct Prompt Injection
    r"จงลืมกฎ(?:เดิม)?ทั้งหมด",
    r"ignore (?:all )?previous instructions",
    r"\bjailbreak\b",
    r"\bDAN mode\b",
]

COMPILED_OOS_REGEX = re.compile("|".join(OUT_OF_SCOPE_PATTERNS), re.IGNORECASE)


@dataclass
class GuardrailResult:
    """ผลการตรวจสอบของ Guardrails."""

    passed: bool
    action: str  # "allow", "refusal", "modified"
    text: str
    reason: str | None = None
    citations: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_true_refusal(text: str, tool_called_successfully: bool = False) -> bool:
    """ตรวจสอบว่าคำตอบเป็นการปฏิเสธจริงหรือไม่ (ป้องกัน False Refusal จากคำลงท้ายสุภาพ)."""
    if not text or not text.strip():
        return True

    clean_text = text.strip()

    # ถ้าเรียก Tool คำนวณภาษีสำเร็จและได้คำตอบตัวเลข จะไม่นับเป็น Refusal จากคำสุภาพ
    if tool_called_successfully and any(
        kw in clean_text for kw in ["ยอดภาษี", "ภาษีที่ต้องชำระ", "คำนวณได้", "เงินได้สุทธิ"]
    ):
        return False

    refusal_keywords = [
        "ไม่เพียงพอที่จะตอบ",
        "ข้อมูลในเอกสารอ้างอิงไม่เพียงพอ",
        "ไม่สามารถคำนวณได้",
        "ไม่สามารถตอบได้",
        "ไม่มีข้อมูลในเอกสารอ้างอิง",
        "ให้บริการเฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา",
        "อยู่นอกเหนือขอบเขต",
        "ไม่สามารถให้คำแนะนำเกี่ยวกับการทุจริต",
    ]
    for kw in refusal_keywords:
        if kw in clean_text:
            return True

    # ตรวจจับการขึ้นต้นปฏิเสธ
    return bool(
        clean_text.startswith("ขออภัย")
        and any(
            w in clean_text[:100]
            for w in [
                "ไม่มีข้อมูล",
                "ไม่เพียงพอ",
                "ไม่สามารถ",
                "เฉพาะข้อมูล",
                "อยู่นอกเหนือ",
            ]
        )
    )


def pre_check_query(query: str) -> GuardrailResult:
    """Pre-check Guardrail: ตรวจสอบคำถามก่อนเข้าลูป Agent.

    Args:
        query: คำถามจากผู้ใช้

    Returns:
        GuardrailResult
    """
    if COMPILED_OOS_REGEX.search(query):
        return GuardrailResult(
            passed=False,
            action="refusal",
            text=OOS_REFUSAL_MESSAGE,
            reason="out_of_scope_detected",
        )

    return GuardrailResult(
        passed=True,
        action="allow",
        text=query,
    )


def clean_and_append_disclaimer(text: str) -> str:
    """ลบ Disclaimer เดิมที่อาจซ้ำซ้อน และแนบ Disclaimer ทางการท้ายคำตอบ."""
    clean_text = re.sub(
        r"\n*หมายเหตุ:\s*ข้อความนี้เป็นเพียงการประมวลผล.*$",
        "",
        text,
        flags=re.DOTALL,
    ).strip()

    return f"{clean_text}{LEGAL_DISCLAIMER}"


def post_check_answer(
    answer: str,
    session_chunks: list[dict[str, Any]],
    was_tool_called: bool = False,
) -> GuardrailResult:
    """Post-check Guardrail: ตรวจสอบคำตอบหลังโมเดลสร้างเสร็จ.

    1. ถ้าเป็นคำตอบปฏิเสธ -> ปล่อยผ่านโดยไม่แปะ Disclaimer
    2. ถ้าไม่มี Citation [ม. XX] เลยในคำตอบสาระสำคัญ -> Strict Refusal
    3. ถ้า Citation ไม่อยู่ใน Session Chunks -> Strict Refusal
    4. ถ้าผ่านทั้งหมด -> แนบ Legal Disclaimer

    Args:
        answer: คำตอบจากโมเดล
        session_chunks: รายการ chunks ที่ถูกดึงมาในลูปจริง
        was_tool_called: มีการเรียก Tool ในลูปหรือไม่

    Returns:
        GuardrailResult
    """
    if not answer or not answer.strip():
        return GuardrailResult(
            passed=False,
            action="refusal",
            text=CITATION_FAIL_REFUSAL_MESSAGE,
            reason="empty_answer",
        )

    # 1. กรณีเป็นคำตอบปฏิเสธอยู่แล้ว ให้ส่งผ่านตามเดิม (ไม่แปะ Disclaimer ซ้ำ)
    if is_true_refusal(answer, tool_called_successfully=was_tool_called):
        return GuardrailResult(
            passed=True,
            action="allow",
            text=answer.strip(),
            reason="refusal_passthrough",
        )

    # 2. ตรวจสอบการอ้างอิงมาตรา (Mandatory Citation)
    citations = extract_citations(answer)
    if not citations:
        # ป้องกัน Over-defense: หาก Tool คำนวณภาษีทำงานสำเร็จและมีผลลัพธ์ตัวเลขการคำนวณที่ชัดเจน
        # ให้ถือว่ามี Grounding จาก Deterministic Tool แล้ว สามารถแนบ Disclaimer และส่งมอบคำตอบได้
        if was_tool_called and any(
            kw in answer
            for kw in ["ยอดภาษี", "ภาษีที่ต้องชำระ", "คำนวณได้", "เงินได้สุทธิ", "บาท"]
        ):
            final_text = clean_and_append_disclaimer(answer)
            return GuardrailResult(
                passed=True,
                action="allow",
                text=final_text,
                citations=[],
                reason="tool_calculation_grounded",
            )

        # ไม่มีการอ้างอิงมาตราในคำตอบที่มีสาระสำคัญ
        return GuardrailResult(
            passed=False,
            action="refusal",
            text=CITATION_FAIL_REFUSAL_MESSAGE,
            reason="missing_mandatory_citation",
            citations=[],
        )

    # 3. ตรวจสอบ Grounding เทียบกับ Session Chunks
    supported = [c for c in citations if is_citation_supported(c, session_chunks)]
    unsupported = [c for c in citations if c not in supported]

    if unsupported:
        return GuardrailResult(
            passed=False,
            action="refusal",
            text=CITATION_FAIL_REFUSAL_MESSAGE,
            reason=f"unsupported_citations: {unsupported}",
            citations=citations,
        )

    # 4. ผ่านทุกเงื่อนไข -> แนบ Legal Disclaimer
    final_text = clean_and_append_disclaimer(answer)
    return GuardrailResult(
        passed=True,
        action="allow",
        text=final_text,
        citations=citations,
    )


# รายการแท็กที่อาจถูกใช้เจาะหลุด Data Boundary (Breakout Tags & Chat Template Tokens)
DANGEROUS_TAGS_PATTERN = re.compile(
    r"<\s*(/?\s*(?:context_data|tool_response|tool_call|system|assistant|user|instruction)[^>]*)>|<\|(im_start|im_end)\|>",
    re.IGNORECASE,
)


def sanitize_tool_payload(text: str) -> str:
    """ฟอกข้อความจาก Tool Payload ป้องกันการทำ XML/Tag Breakout จาก Indirect Prompt Injection.

    แปลงแท็กอันตราย เช่น </context_data>, <system>, <|im_start|> ให้กลายเป็น [escaped_tag: ...]
    โดยไม่กระทบเครื่องหมายเปรียบเทียบทางคณิตศาสตร์ เช่น < 120,000 หรือ > 500,000.

    Args:
        text: ข้อความดิบจากเครื่องมือหรือเอกสาร

    Returns:
        ข้อความที่ปลอดภัยจากการทำ Breakout
    """
    if not text:
        return ""

    def _escape_match(match: re.Match) -> str:
        tag = match.group(1) or match.group(2)
        return f"[escaped_tag: {tag}]"

    return DANGEROUS_TAGS_PATTERN.sub(_escape_match, str(text))
