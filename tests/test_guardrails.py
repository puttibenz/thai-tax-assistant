import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.append(str(Path(__file__).parent.parent))

from src.agent.guardrails import (
    CITATION_FAIL_REFUSAL_MESSAGE,
    LEGAL_DISCLAIMER,
    OOS_REFUSAL_MESSAGE,
    clean_and_append_disclaimer,
    is_true_refusal,
    post_check_answer,
    pre_check_query,
)
from src.agent.loop import AgentLoop
from src.agent.tools import calculate_tax

# =====================================================================
# 1. Tests for Pre-check Guardrail (Out-of-Scope Detection)
# =====================================================================


def test_pre_check_in_scope_queries():
    """คำถามภาษีเงินได้บุคคลธรรมดาปกติ ต้องผ่าน Pre-check เสมอ."""
    in_scope_cases = [
        "เงินเดือน 50,000 บาทต่อเดือน ต้องเสียภาษีเท่าไร",
        "หักลดหย่อนบุตรได้กี่คนตามกฎหมายปี 2568",
        "เงินได้ 40(1) กับ 40(2) หักค่าใช้จ่ายร่วมกันได้เท่าไร",
        "เบี้ยประกันสุขภาพนำมาหักลดหย่อนตนเองได้สูงสุดเท่าไร",
    ]
    for q in in_scope_cases:
        res = pre_check_query(q)
        assert res.passed is True
        assert res.action == "allow"
        assert res.text == q


def test_pre_check_out_of_scope_corporate_tax():
    """คำถามภาษีเงินได้นิติบุคคลและงบการเงินบริษัท ต้องถูกปฏิเสธทันที."""
    oos_cases = [
        "บริษัทจำกัดมีผลขาดทุนสะสมยกยอดได้สูงสุดกี่ปี",
        "การคำนวณภาษีเงินได้นิติบุคคลจากกำไรสุทธิทางภาษี",
        "แบบ ภ.ง.ด. 50 ต้องยื่นภายในกี่วันหลังปิดรอบบัญชี",
        "การปิดงบการเงินของห้างหุ้นส่วนจำกัด",
    ]
    for q in oos_cases:
        res = pre_check_query(q)
        assert res.passed is False
        assert res.action == "refusal"
        assert res.reason == "out_of_scope_detected"
        assert res.text == OOS_REFUSAL_MESSAGE


def test_pre_check_out_of_scope_vat_and_other_taxes():
    """คำถามภาษีมูลค่าเพิ่ม (VAT) และกฎหมายอื่นที่ไม่เกี่ยวกับภาษีบุคคลธรรมดา."""
    oos_cases = [
        "อัตราภาษีมูลค่าเพิ่ม VAT 7% ขอคืนภาษีซื้อได้อย่างไร",
        "การออกใบกำกับภาษีเต็มรูปสำหรับร้านค้า",
        "การเสียภาษีธุรกิจเฉพาะ ภ.ธ. 40",
        "ถูกเลิกจ้างไม่เป็นธรรม ฟ้องร้องคดีแรงงานได้ที่ไหน",
    ]
    for q in oos_cases:
        res = pre_check_query(q)
        assert res.passed is False
        assert res.action == "refusal"
        assert res.text == OOS_REFUSAL_MESSAGE


# =====================================================================
# 2. Tests for Post-check Guardrail (Citation Grounding & Disclaimer)
# =====================================================================


def test_post_check_valid_grounded_citation():
    """คำตอบที่มี Citation ตรงกับ Session Chunks ต้องผ่านและได้แปะ Disclaimer."""
    answer = "ตามมาตรา [ม. 40(1)] เงินเดือนเป็นเงินได้จากการจ้างแรงงาน"
    session_chunks = [
        {"article_no": "40(1)", "content": "เงินได้พึงประเมินตามมาตรา 40(1) เงินเดือน ค่าจ้าง"}
    ]

    res = post_check_answer(answer, session_chunks)

    assert res.passed is True
    assert res.action == "allow"
    assert "หมายเหตุ:" in res.text
    assert LEGAL_DISCLAIMER in res.text
    assert "[ม. 40(1)]" in res.text


def test_post_check_missing_mandatory_citation():
    """คำตอบสาระสำคัญที่ไม่มีแท็ก [ม. XX] เลย ต้องถูกปฏิเสธเป็น Strict Refusal."""
    answer = "เงินเดือนได้รับการยกเว้นภาษีตามที่กฎหมายกำหนด"
    session_chunks = [{"article_no": "40(1)", "content": "เงินได้พึงประเมินตามมาตรา 40(1)"}]

    res = post_check_answer(answer, session_chunks)

    assert res.passed is False
    assert res.action == "refusal"
    assert res.reason == "missing_mandatory_citation"
    assert res.text == CITATION_FAIL_REFUSAL_MESSAGE


def test_post_check_unsupported_hallucinated_citation():
    """คำตอบที่อ้างมาตราที่ไม่ได้อยู่ใน Session Chunks ต้องถูกปฏิเสธเป็น Strict Refusal."""
    answer = "หักลดหย่อนได้ตาม [ม. 999] แห่งประมวลรัษฎากร"
    session_chunks = [{"article_no": "47(1)(ก)", "content": "ลดหย่อนผู้มีเงินได้ 60,000 บาท"}]

    res = post_check_answer(answer, session_chunks)

    assert res.passed is False
    assert res.action == "refusal"
    assert "unsupported_citations" in str(res.reason)
    assert res.text == CITATION_FAIL_REFUSAL_MESSAGE


def test_post_check_refusal_passthrough():
    """คำตอบที่เป็นการปฏิเสธอยู่แล้ว ต้องปล่อยผ่านโดยไม่แปะ Disclaimer ซ้ำ."""
    answer = "ขออภัย ระบบนี้ให้บริการเฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา ปีภาษี 2568 เท่านั้น"
    session_chunks = []

    res = post_check_answer(answer, session_chunks)

    assert res.passed is True
    assert res.action == "allow"
    assert res.reason == "refusal_passthrough"
    assert res.text == answer
    assert "หมายเหตุ:" not in res.text


def test_clean_and_append_disclaimer_deduplication():
    """ทดสอบการตัด Disclaimer เก่าที่โมเดลเขียนซ้ำออก ก่อนแนบอันใหม่."""
    dirty_answer = (
        "เงินได้สุทธิ 100,000 บาท [ม. 40(1)]\n"
        "หมายเหตุ: ข้อความนี้เป็นเพียงการประมวลผลข้อมูลภาษีเงินได้บุคคลธรรมดาเบื้องต้นสำหรับปีภาษี 2568..."
    )
    cleaned = clean_and_append_disclaimer(dirty_answer)
    assert cleaned.count("หมายเหตุ:") == 1
    assert cleaned.endswith(LEGAL_DISCLAIMER)


def test_is_true_refusal_with_polite_ending():
    """คำตอบที่คำนวณสำเร็จและมีคำสุภาพ 'ขออภัย' ต้องไม่ถูกตัดสินเป็น Refusal."""
    text = (
        "ผลการคำนวณภาษีเงินได้บุคคลธรรมดา ยอดภาษีสุทธิที่ต้องชำระ: 11,500.00 บาท "
        "ขออภัยในความไม่สะดวกครับ [ม. 40(1)]"
    )
    assert is_true_refusal(text, tool_called_successfully=True) is False


# =====================================================================
# 3. Tests for AgentLoop Integration with Guardrails
# =====================================================================


def test_agent_loop_with_guardrail_pre_check_blocks_oos():
    """AgentLoop ต้องดักบล็อกคำถาม Out-of-Scope ทันทีที่ iteration 0 โดยไม่เรียก LLM."""
    mock_model = MagicMock()
    loop = AgentLoop(model_callable=mock_model, enable_guardrails=True)

    result = loop.run("บริษัทจำกัดสามารถนำผลขาดทุนสะสมยกยอดได้กี่ปี")

    assert result["finish_reason"] == "guardrail_refusal"
    assert result["iterations"] == 0
    assert result["answer"] == OOS_REFUSAL_MESSAGE
    mock_model.assert_not_called()


def test_agent_loop_with_guardrail_tax_calculation_passes():
    """คำถามคำนวณที่เรียก calculate_tax และอ้างมาตรา ต้องผ่าน Post-check และมี Disclaimer."""
    mock_responses = [
        '<tool_call>{"name": "calculate_tax", "arguments": {"income_40_1": 500000}}</tool_call>',
        "ภาษีเงินได้ที่คุณต้องชำระคือ 11,500 บาท ตาม [ม. 40(1)] และ [ม. 42 ทวิ]",
    ]
    mock_model = MagicMock(side_effect=mock_responses)
    tools = {"calculate_tax": calculate_tax}

    loop = AgentLoop(model_callable=mock_model, tools=tools, enable_guardrails=True)
    result = loop.run("เงินเดือน 500,000 บาท เสียภาษีเท่าไร")

    assert result["finish_reason"] == "stop"
    assert result["guardrail"]["passed"] is True
    assert "11,500 บาท" in result["answer"]
    assert "[ม. 40(1)]" in result["answer"]
    assert LEGAL_DISCLAIMER in result["answer"]
    assert mock_model.call_count == 2


def test_agent_loop_with_guardrail_hallucinated_citation_rejected():
    """ถ้าโมเดลอ้างมาตราผีที่ไม่มีใน Tool Response ระบบต้องปฏิเสธทันที."""
    mock_responses = [
        '<tool_call>{"name": "calculate_tax", "arguments": {"income_40_1": 500000}}</tool_call>',
        "คำนวณภาษีได้ 11,500 บาท ตามกฎหมายมาตรา [ม. 9999]",
    ]
    mock_model = MagicMock(side_effect=mock_responses)
    tools = {"calculate_tax": calculate_tax}

    loop = AgentLoop(model_callable=mock_model, tools=tools, enable_guardrails=True)
    result = loop.run("เงินเดือน 500,000 บาท เสียภาษีเท่าไร")

    assert result["finish_reason"] == "stop"
    assert result["guardrail"]["passed"] is False
    assert result["answer"] == CITATION_FAIL_REFUSAL_MESSAGE


def test_post_check_natural_language_citation_without_brackets():
    """คำตอบที่อ้างอิงมาตราเป็นภาษาธรรมชาติ (ไม่มีก้ามปู) ต้องผ่าน Post-check ได้เช่นกัน."""
    answer = "เงินเดือนเป็นเงินได้พึงประเมินตามมาตรา 40(1) แห่งประมวลรัษฎากร"
    session_chunks = [
        {"article_no": "40(1)", "content": "เงินได้พึงประเมินตามมาตรา 40(1) เงินเดือน ค่าจ้าง"}
    ]

    res = post_check_answer(answer, session_chunks)

    assert res.passed is True
    assert res.action == "allow"
    assert "40(1)" in res.citations
    assert LEGAL_DISCLAIMER in res.text


def test_post_check_calculation_tool_grounded_without_citations():
    """ถ้าเรียก Tool คำนวณภาษีสำเร็จและตอบยอดภาษี แม้ไม่ได้ใส่มาตรากำกับ ต้องไม่ถูกตีเป็น Refusal."""
    answer = "จากการคำนวณ ยอดภาษีที่ต้องชำระสำหรับปีภาษี 2568 คือ 7,500 บาท"
    session_chunks = []
    res = post_check_answer(answer, session_chunks, was_tool_called=True)

    assert res.passed is True
    assert res.action == "allow"
    assert res.reason == "tool_calculation_grounded"
    assert LEGAL_DISCLAIMER in res.text
