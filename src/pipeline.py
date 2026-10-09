from pathlib import Path
from collections import Counter

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType
from src.chunking.statute_chunker import chunk_statute_from_file
from src.chunking.manual_chunker import chunk_manual_from_file


def load_curated_tables(tables_dir: Path) -> list[Chunk]:
    """อ่านตาราง Markdown จาก data/processed/tables/ แล้วแปลงเป็น Chunks"""
    chunks: list[Chunk] = []
    if not tables_dir.exists():
        return chunks

    for md_file in sorted(tables_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8").strip()
        first_line = content.split("\n")[0].replace("#", "").strip()

        chunks.append(
            Chunk(
                chunk_id=f"table-{md_file.stem}",
                text=content,
                metadata=ChunkMetadata(
                    source=f"tables/{md_file.name}",
                    doc_type=DocumentType.MANUAL,
                    title=f"ตาราง: {first_line}",
                    tax_year=2568,
                ),
            )
        )

    return chunks


def run_pipeline(
    raw_dir: Path = Path("data/raw"),
    tables_dir: Path = Path("data/processed/tables"),
    output_file: Path = Path("data/processed/chunks.jsonl"),
) -> list[Chunk]:
    print("🚀 Starting ThaiTax Data Processing Pipeline...")
    all_chunks: list[Chunk] = []

    # HTML
    statute_path = raw_dir / "pit_general_info.html"
    if statute_path.exists():
        statute_chunks = chunk_statute_from_file(statute_path)
        all_chunks.extend(statute_chunks)
        print(f"  ✅ Statute Chunks: {len(statute_chunks)} chunks")

    # ประมวลผลคำสั่งกรมสรรพากร ป.161 (PDF)
    order_path = raw_dir / "rd_order_p161_2566.pdf"
    if order_path.exists():
        order_chunks = chunk_manual_from_file(order_path)
        all_chunks.extend(order_chunks)
        print(f"  ✅ Revenue Order Chunks: {len(order_chunks)} chunks")

    # ประมวลผลคู่มือ ภ.ง.ด. 90 (PDF)
    manual_path = raw_dir / "pnd90_instructions_2568.pdf"
    if manual_path.exists():
        manual_chunks = chunk_manual_from_file(manual_path)
        all_chunks.extend(manual_chunks)
        print(f"  ✅ PND90 Manual Chunks: {len(manual_chunks)} chunks")

    # Curated Tables
    table_chunks = load_curated_tables(tables_dir)
    all_chunks.extend(table_chunks)
    print(f"  ✅ Curated Table Chunks: {len(table_chunks)} chunks")

    # ตรวจสอบความซ้ำซ้อนของ Chunk ID
    chunk_ids = [c.chunk_id for c in all_chunks]
    counts = Counter(chunk_ids)
    duplicates = [cid for cid, count in counts.items() if count > 1]
    if duplicates:
        print(f"\n❌ พบ Chunk ID ซ้ำกันดังนี้ ({len(duplicates)} รายการ):")
        for dup in duplicates:
            print(f"   - {dup} (ซ้ำ {counts[dup]} ครั้ง)")
        raise ValueError(f"❌ Detected duplicate chunk IDs in pipeline: {duplicates}")

    # บันทึก data/processed/chunks.jsonl
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(chunk.model_dump_json() + "\n")

    print("\n🎉 Pipeline Finished Successfully!")
    print(f"📦 Total Chunks: {len(all_chunks):,} saved to {output_file}")
    return all_chunks


if __name__ == "__main__":
    run_pipeline()
