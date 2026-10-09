import sys
from pathlib import Path

import trafilatura
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking.fixed_chunker import chunk_fixed_text
from src.chunking.schema import Chunk, DocumentType
from src.cleaning import clean_thai_text


def load_structure_aware_chunks(jsonl_path: Path) -> list[Chunk]:
    lines = jsonl_path.read_text(encoding="utf-8").strip().split("\n")
    return [Chunk.model_validate_json(line) for line in lines]


def generate_fixed_chunks(raw_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []

    # HTML
    statute_file = raw_dir / "pit_general_info.html"
    if statute_file.exists():
        raw_html = statute_file.read_text(encoding="utf-8")
        extracted = trafilatura.extract(raw_html) or ""
        cleaned = clean_thai_text(extracted)
        chunks.extend(
            chunk_fixed_text(cleaned, statute_file.name, DocumentType.STATUTE)
        )

    # PDF ป.161
    order_file = raw_dir / "rd_order_p161_2566.pdf"
    if order_file.exists():
        reader = PdfReader(str(order_file))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        cleaned = clean_thai_text(text)
        chunks.extend(chunk_fixed_text(cleaned, order_file.name, DocumentType.ORDER))

    # PDF ภ.ง.ด. 90
    manual_file = raw_dir / "pnd90_instructions_2568.pdf"
    if manual_file.exists():
        reader = PdfReader(str(manual_file))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        cleaned = clean_thai_text(text)
        chunks.extend(chunk_fixed_text(cleaned, manual_file.name, DocumentType.MANUAL))

    return chunks


def print_stats(name: str, chunks: list[Chunk]) -> None:
    lengths = [len(c.text) for c in chunks]
    has_article = sum(1 for c in chunks if c.metadata.article_no is not None)
    print(f"\n📊 --- [{name}] ---")
    print(f"  • จำนวน Chunks ทั้งหมด: {len(chunks):,}")
    print(f"  • ขนาดต่ำสุด (Min):     {min(lengths):,} ตัวอักษร")
    print(f"  • ขนาดเฉลี่ย (Mean):    {sum(lengths) / len(lengths):.1f} ตัวอักษร")
    print(f"  • ขนาดยาวสุด (Max):     {max(lengths):,} ตัวอักษร")
    print(
        f"  • มี Article No:       {has_article}/{len(chunks)} ({has_article / len(chunks) * 100:.1f}%)"
    )


def main():
    raw_dir = Path("data/raw")
    jsonl_path = Path("data/processed/chunks.jsonl")
    # 1. โหลดผลลัพธ์ Structure-aware
    struct_chunks = load_structure_aware_chunks(jsonl_path)
    print_stats("Structure-aware Chunking (Proposed)", struct_chunks)
    # 2. รันผลลัพธ์ Fixed-size
    fixed_chunks = generate_fixed_chunks(raw_dir)
    print_stats("Fixed-size Chunking (Baseline: 800 chars)", fixed_chunks)


if __name__ == "__main__":
    main()
