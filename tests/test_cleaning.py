import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cleaning import (
    clean_thai_text,
    convert_thai_digits,
    fix_broken_lines,
    fix_broken_thai_spaces,
    normalize_thai_unicode,
)


def test_normalize_thai_unicode():
    assert normalize_thai_unicode("สำาหรับผู้มีเงินได้") == "สำหรับผู้มีเงินได้"
    assert normalize_thai_unicode("ชำาระภาษี") == "ชำระภาษี"
    assert normalize_thai_unicode("คำานวณ") == "คำนวณ"


def test_fix_broken_thai_spaces():
    assert fix_broken_thai_spaces("แ ห ่ ง") == "แห่ง"
    assert fix_broken_thai_spaces("เป็ น") == "เป็น"
    assert fix_broken_thai_spaces("ช ่ ว ย") == "ช่วย"
    assert fix_broken_thai_spaces("ภาษี   เงินได้") == "ภาษี เงินได้"


def test_convert_thai_digits():
    assert convert_thai_digits("มาตรา ๔๑ ปี ๒๕๖๘") == "มาตรา 41 ปี 2568"


def test_fix_broken_lines():
    text = "ผู้มีเงินได้ตามมาตรา 40\nแห่งประมวลรัษฎากร ได้แก่:\n1. ผู้ที่เป็นโสด\n2. ผู้ที่มีคู่สมรส"
    expected = "ผู้มีเงินได้ตามมาตรา 40 แห่งประมวลรัษฎากร ได้แก่:\n1. ผู้ที่เป็นโสด\n2. ผู้ที่มีคู่สมรส"
    assert fix_broken_lines(text) == expected


def test_clean_thai_text_pipeline():
    raw_input = "สำาหรับ ผู้มีเงินได้ตาม มาตรา ๔๐\nแ ห ่ ง ประมวลรัษฎากร"
    expected = "สำหรับ ผู้มีเงินได้ตาม มาตรา 40 แห่ง ประมวลรัษฎากร"
    assert clean_thai_text(raw_input) == expected
