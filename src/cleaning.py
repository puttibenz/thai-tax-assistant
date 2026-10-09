import re

from pythainlp.util import normalize, thai_digit_to_arabic_digit

THAI_MARKS = r"[ัิีึืฺุู็่้๊๋์]"


def normalize_thai_unicode(text: str) -> str:
    text = text.replace("ำา", "ํา")
    return normalize(text)


def fix_broken_thai_spaces(text: str) -> str:
    # 1. ดูดสระหน้าให้ติดกับพยัญชนะ (เช่น "แ  ห" -> "แห")
    text = re.sub(r"([เแโใไ])\s+([ก-ฮ])", r"\1\2", text)
    # 2. ดูดวรรณยุกต์/สระบน ให้ติดกับพยัญชนะ (เช่น "ห  ่" -> "ห่")
    text = re.sub(rf"([ก-ฮ])\s+({THAI_MARKS})", r"\1\2", text)
    # 3. ดูดตัวสะกดที่เคาะแยกออกไปให้กลับมาติด (เช่น "เป็  น" -> "เป็น")
    text = re.sub(rf"({THAI_MARKS})\s+([ก-ฮ])", r"\1\2", text)
    # 4. ยุบช่องว่างที่เคาะห่างๆ หลายเคาะ ให้เหลือ 1 เคาะ
    text = re.sub(r"[ ]{2,}", " ", text)

    text = re.sub(r"([ก-ฮ][่้๊๋]?ว)\s+([ก-ฮ])", r"\1\2", text)
    return text


def convert_thai_digits(text: str) -> str:
    return thai_digit_to_arabic_digit(text)


def fix_broken_lines(text: str) -> str:
    list_items = r"(?:\d+\.|\(\d+\)|\([ก-ฮ]\)|[-•*]|ข้อ\s*\d+|มาตรา\s*\d+)"

    pattern = rf"(?<!\n)\n(?!\s*(?:\n|{list_items}))"

    return re.sub(pattern, " ", text)


def clean_thai_text(text: str) -> str:
    text = normalize_thai_unicode(text)  # 1. สระ/วรรณยุกต์/สระอำ
    text = fix_broken_lines(text)  # 2. เชื่อมบรรทัดที่ขาดกลางประโยค
    text = fix_broken_thai_spaces(text)  # 3. ดูดคำที่เว้นวรรคแตก
    text = convert_thai_digits(text)  # 4. แปลงเลขไทยเป็นอารบิก

    return text.strip()
