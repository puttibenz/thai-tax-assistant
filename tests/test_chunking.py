import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.fixed_chunker import chunk_fixed_text
from src.chunking.manual_chunker import chunk_manual_from_file, chunk_revenue_order
from src.chunking.schema import DocumentType
from src.chunking.statute_chunker import chunk_statute


def test_chunk_single_article():
    sample = "มาตรา 38 ภาษีเงินได้นี้อยู่ในประเภทภาษีอากรประเมิน และให้เจ้าพนักงานประเมินเป็นผู้ประเมิน"
    chunks = chunk_statute(sample)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "rd-art-38"
    assert chunks[0].metadata.article_no == "38"
    assert chunks[0].metadata.paragraph_no is None
    assert chunks[0].metadata.doc_type == DocumentType.STATUTE


def test_chunk_sub_articles_with_header():
    sample = """มาตรา 40 เงินได้พึงประเมินนั้น คือเงินได้ประเภทต่อไปนี้
(1) เงินได้เนื่องจากการจ้างแรงงาน เงินเดือน
(2) เงินได้เนื่องจากหน้าที่หรือตำแหน่งงาน ค่านายหน้า"""
    chunks = chunk_statute(sample)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "rd-art-40-p1"
    assert chunks[0].metadata.paragraph_no == "1"
    assert "[มาตรา 40 เงินได้พึงประเมินนั้น คือเงินได้ประเภทต่อไปนี้]" in chunks[0].text
    assert "(1) เงินได้เนื่องจากการจ้างแรงงาน เงินเดือน" in chunks[0].text

    assert chunks[1].chunk_id == "rd-art-40-p2"
    assert chunks[1].metadata.paragraph_no == "2"


def test_chunk_thai_extension_and_cross_reference():
    sample = """มาตรา 42 ทวิ เงินได้พึงประเมินตามมาตรา 40 (1) และ (2) ยอมให้หักค่าใช้จ่ายเป็นการเหมา
มาตรา 43 ให้ผู้มีเงินได้แสดงรายการเงินได้"""
    chunks = chunk_statute(sample)
    # ต้องได้ 2 chunks เท่านั้น (ต้องไม่ตัดคำว่า "ตามมาตรา 40" กลางประโยค)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "rd-art-42_ทวิ"
    assert chunks[0].metadata.article_no == "42 ทวิ"
    assert chunks[1].chunk_id == "rd-art-43"
    assert chunks[1].metadata.article_no == "43"


def test_chunk_revenue_order():
    sample = """คำสั่งกรมสรรพากร ที่ ป.161/2566 เรื่อง การเสียภาษีเงินได้ตามมาตรา 41 วรรคสอง
กรมสรรพากรจึงมีคำสั่ง ดังต่อไปนี้
ข้อ 1 บุคคลซึ่งเป็นผู้อยู่ในประเทศไทยและมีเงินได้จากต่างประเทศ
ข้อ 2 บรรดาระเบียบ ข้อบังคับ คำสั่งใดที่ขัดหรือแย้ง ให้ยกเลิก
ข้อ 3 คำสั่งนี้ให้เริ่มใช้บังคับตั้งแต่วันที่ 1 มกราคม 2567 เป็นต้นไป"""
    chunks = chunk_revenue_order(sample)
    assert len(chunks) == 3
    assert chunks[0].chunk_id == "rd-order-p161-c1"
    assert chunks[0].metadata.doc_type == DocumentType.ORDER
    assert chunks[0].metadata.effective_date == "2567-01-01"
    assert "[คำสั่งกรมสรรพากร ที่ ป.161/2566" in chunks[0].text
    assert "ข้อ 1 บุคคลซึ่งเป็นผู้อยู่ในประเทศไทย" in chunks[0].text
    assert chunks[1].chunk_id == "rd-order-p161-c2"
    assert chunks[2].chunk_id == "rd-order-p161-c3"


def test_chunk_manual_from_actual_pdf():
    # ทดสอบรันกับไฟล์ PDF จริงในโปรเจกต์
    order_path = Path("data/raw/rd_order_p161_2566.pdf")
    if order_path.exists():
        chunks = chunk_manual_from_file(order_path)
        assert len(chunks) >= 3
        assert all(c.metadata.doc_type == DocumentType.ORDER for c in chunks)
    pnd90_path = Path("data/raw/pnd90_instructions_2568.pdf")
    if pnd90_path.exists():
        chunks = chunk_manual_from_file(pnd90_path)
        assert len(chunks) == 18  # มีทั้งหมด 18 หน้า
        assert chunks[0].chunk_id == "pnd90-page-01"
        assert chunks[17].chunk_id == "pnd90-page-18"


def test_chunk_thai_extension_benja():
    sample = """มาตรา 57 ในกรณีที่ผู้มีเงินได้เป็นผู้เยาว์ ให้ผู้แทนโดยชอบธรรมมีหน้าที่ยื่นรายการ
มาตรา 57 เบญจ ในกรณีที่ผู้มีเงินได้ถึงแก่ความตาย ให้ผู้จัดการมรดกมีหน้าที่ยื่นรายการ"""
    chunks = chunk_statute(sample)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "rd-art-57"
    assert chunks[0].metadata.article_no == "57"
    assert chunks[1].chunk_id == "rd-art-57_เบญจ"
    assert chunks[1].metadata.article_no == "57 เบญจ"


def test_chunk_fixed_text():
    sample = "ข้อความทดสอบสำหรับการตัดแบ่งแบบคงที่ " * 50
    chunks = chunk_fixed_text(
        sample, "sample.txt", DocumentType.STATUTE, chunk_size=200, chunk_overlap=50
    )
    assert len(chunks) > 1
    assert chunks[0].chunk_id.startswith("fixed-sample-")
    assert chunks[0].metadata.doc_type == DocumentType.STATUTE
    assert chunks[0].metadata.article_no is None


def test_chunk_fixed_text_invalid_overlap():
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_fixed_text(
            "ข้อความ",
            "sample.txt",
            DocumentType.STATUTE,
            chunk_size=100,
            chunk_overlap=100,
        )
