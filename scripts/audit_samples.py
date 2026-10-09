import re
import sys
from pathlib import Path

import trafilatura
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.cleaning import clean_thai_text


def get_pdf_samples(pdf_path: Path, prefix: str) -> list[dict]:
    """ดึงตัวอย่างทีละหน้าจาก PDF"""
    reader = PdfReader(str(pdf_path))
    samples = []
    for i, page in enumerate(reader.pages):
        raw_text = page.extract_text() or ""
        cleaned = clean_thai_text(raw_text)
        samples.append(
            {
                "id": f"{prefix}-PAGE-{i + 1:02d}",
                "source": pdf_path.name,
                "text": cleaned,
            }
        )

    return samples


def get_html_samples(html_path: Path) -> list[dict]:
    """ดึงตัวอย่างแยกตามมาตราจาก HTML"""
    raw_html = html_path.read_text(encoding="utf-8")
    extracted = trafilatura.extract(raw_html) or ""
    cleaned = clean_thai_text(extracted)

    # ตัดแบ่งตามคำว่า "มาตรา XX
    sections = re.split(r"(?=มาตรา\s+\d+)", cleaned)
    samples = []
    for i, sec in enumerate(sections):
        sec_text = sec.strip()
        if len(sec_text) > 30:  # กรองทิ้งเฉพาะข้อความที่สั้นเกินไป
            samples.append(
                {
                    "id": f"HTML-SEC-{i + 1:02d}",
                    "source": html_path.name,
                    "text": sec_text,
                }
            )

    return samples


def main() -> None:
    raw_dir = Path("data/raw")
    output_file = Path("docs/experiments/audit_samples.txt")

    samples = []
    samples.extend(get_pdf_samples(raw_dir / "pnd90_instructions_2568.pdf", "PND90"))

    samples.extend(get_pdf_samples(raw_dir / "rd_order_p161_2566.pdf", "ORDER-161"))

    samples.extend(get_html_samples(raw_dir / "pit_general_info.html"))

    print(f"รวบรวมตัวอย่างได้ทั้งหมด: {len(samples)} ตัวอย่าง")

    with open(output_file, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(f"=== SAMPLE ID: {s['id']} ({s['source']}) ===\n")
            f.write(s["text"] + "\n\n")

    print(f"บันทึกไฟล์ตัวอย่างไว้ที่: {output_file}")


if __name__ == "__main__":
    main()
