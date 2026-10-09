from pathlib import Path

import pdfplumber
from pypdf import PdfReader


def load_pdf_file(file_path: str | Path) -> PdfReader:
    return PdfReader(file_path)


def parse_with_pypdf(pdf_file: PdfReader, page_limit: int | None = None) -> str:
    text = ""
    pages = pdf_file.pages[:page_limit] if page_limit is not None else pdf_file.pages
    for page in pages:
        text += (page.extract_text() or "") + "\n"
    return text


def parse_with_pdfplumber(pdf_file: str, page_limit: int | None = None) -> str:
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        pages = pdf.pages[:page_limit] if page_limit is not None else pdf.pages
        for page in pages:
            text += (page.extract_text() or "") + "\n"
    return text


def print_comparison(doc_name: str, pypdf_result: str, pdfplumber_result: str) -> None:
    print("\n" + "=" * 70)
    print(f"📄 PDF PARSER COMPARISON: {doc_name}")
    print("=" * 70)
    print(f"pypdf text length      : {len(pypdf_result):,} chars")
    print(f"pdfplumber text length : {len(pdfplumber_result):,} chars")
    print("\n" + "-" * 70)
    print("🔍 [pypdf] - Sample Text (First 600 chars):")
    print("-" * 70)
    print(pypdf_result[:600])
    print("\n" + "-" * 70)
    print("🔍 [pdfplumber] - Sample Text (First 600 chars):")
    print("-" * 70)
    print(pdfplumber_result[:600])
    print("=" * 70 + "\n")


def main() -> None:
    raw_dir = Path("data/raw")

    test_files = [
        ("rd_order_p161_2566.pdf", 1),
        ("pnd90_instructions_2568.pdf", 1),
    ]

    for file_name, page_limit in test_files:
        file_path = raw_dir / file_name

        if not file_path.exists():
            print(f"⚠️ ไม่พบไฟล์: {file_path}")
            continue

        pypdf_text = parse_with_pypdf(load_pdf_file(file_path), page_limit=page_limit)
        pdfplumber_text = parse_with_pdfplumber(file_path, page_limit=page_limit)

        print_comparison(file_name, pypdf_text, pdfplumber_text)


if __name__ == "__main__":
    main()
