import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from src.evaluation.citation import (
    extract_citations,
    normalize_citation,
    verify_citations,
)


def test_normalize_citation():
    assert normalize_citation("ม. 40(1)") == "40(1)"
    assert normalize_citation("มาตรา  42 ทวิ") == "42ทวิ"
    assert normalize_citation("47") == "47"


def test_extract_citations():
    text = "เงินเดือนเป็นเงินได้ตาม [ม. 40(1)] และได้รับยกเว้นตาม [มาตรา 42] นอกจากนี้ยังระบุ [ม. 40(1)] ซ้ำ"
    cites = extract_citations(text)
    # ต้องดึงมาได้ถูกต้องและไม่ซ้ำ
    assert cites == ["40(1)", "42"]


def test_verify_citations_all_supported():
    answer = "ภาษีเงินได้บุคคลธรรมดาคิดตาม [ม. 40(1)] และ [ม. 42]"
    chunks = [
        {"article_no": "40(1)", "content": "เงินได้พึงประเมิน"},
        {"article_no": "42", "content": "เงินได้ที่ได้รับยกเว้น"},
    ]
    res = verify_citations(answer, chunks)

    assert res["precision"] == 1.0
    assert res["has_hallucination"] is False
    assert res["supported_citations"] == ["40(1)", "42"]
    assert res["hallucinated_citations"] == []


def test_verify_citations_with_hallucination():
    answer = "เงินได้ตาม [ม. 40(1)] แต่นำ [ม. 999] มาอ้างมั่ว"
    chunks = [{"article_no": "40(1)", "content": "เงินได้พึงประเมิน"}]
    res = verify_citations(answer, chunks)

    assert res["precision"] == 0.5
    assert res["has_hallucination"] is True
    assert "999" in res["hallucinated_citations"]


def test_verify_citations_refusal_zero_cites():
    # กรณีปฏิเสธตามสัญญา ไม่มี citation ใดๆ
    answer = "ขออภัย ข้อมูลในเอกสารอ้างอิงไม่เพียงพอที่จะตอบคำถามนี้"
    chunks = [{"article_no": "40", "content": "..."}]
    res = verify_citations(answer, chunks)

    assert res["precision"] == 1.0
    assert res["has_hallucination"] is False
    assert res["cited_articles"] == []


def test_verify_citations_fallback_to_content():
    # กรณี chunk ไม่มี metadata article_no แต่ในเนื้อหามี 'มาตรา 40'
    answer = "ตามที่ระบุใน [ม. 40(1)]"
    chunks = [{"article_no": None, "content": "ตามความใน มาตรา 40 แห่งประมวลรัษฎากร..."}]
    res = verify_citations(answer, chunks)

    assert res["precision"] == 1.0
    assert res["has_hallucination"] is False


def test_verify_citations_partial_number_not_supported():
    # อ้าง [ม. 4] แต่เนื้อหามีแค่ 'มาตรา 40' ต้องไม่ match กัน
    answer = "ตามที่ระบุใน [ม. 4]"
    chunks = [{"article_no": None, "content": "ตามความใน มาตรา 40 แห่งประมวลรัษฎากร..."}]
    res = verify_citations(answer, chunks)

    assert res["precision"] == 0.0
    assert res["has_hallucination"] is True
    assert "4" in res["hallucinated_citations"]


def test_verify_citations_empty_answer():
    # กรณีคำตอบว่างเปล่าจาก API error
    res = verify_citations("", [])
    assert res["precision"] == 0.0
    assert res["has_hallucination"] is False
    assert res["cited_articles"] == []
