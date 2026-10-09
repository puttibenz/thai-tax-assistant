import re
from pathlib import Path

from pypdf import PdfReader

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType
from src.cleaning import clean_thai_text

ORDER_CLAUSE_PATTERN = re.compile(r"ข้อ\s*(\d+)")


def chunk_revenue_order(
    text: str, source: str = "rd_order_p161_2566.pdf"
) -> list[Chunk]:
    chunks: list[Chunk] = []
    matches = list(ORDER_CLAUSE_PATTERN.finditer(text))

    if not matches:
        return [
            Chunk(
                chunk_id="rd-order-p161",
                text=text.strip(),
                metadata=ChunkMetadata(
                    source=source,
                    doc_type=DocumentType.ORDER,
                    title="คำสั่งกรมสรรพากร ที่ ป.161/2566",
                    effective_date="2567-01-01",
                ),
            )
        ]
    intro = text[: matches[0].start()].strip()

    for i, match in enumerate(matches):
        clause_no = match.group(1).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        clause_text = text[start:end].strip()

        enriched_text = f"[{intro}]\n{clause_text}" if intro else clause_text

        chunks.append(
            Chunk(
                chunk_id=f"rd-order-p161-c{clause_no}",
                text=enriched_text,
                metadata=ChunkMetadata(
                    source=source,
                    doc_type=DocumentType.ORDER,
                    title=f"คำสั่งกรมสรรพากร ที่ ป.161/2566 ข้อ {clause_no}",
                    paragraph_no=clause_no,
                    effective_date="2567-01-01",
                ),
            )
        )
    return chunks


def chunk_pnd90_manual(pdf_path: Path) -> list[Chunk]:
    reader = PdfReader(str(pdf_path))
    chunks: list[Chunk] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        if not raw_text.strip():
            continue

        cleaned = clean_thai_text(raw_text)
        first_line = cleaned.split("\n")[0].strip()
        title = f"คู่มือ ภ.ง.ด. 90 หน้า {page_idx}: {first_line[:80]}"

        chunks.append(
            Chunk(
                chunk_id=f"pnd90-page-{page_idx:02d}",
                text=cleaned,
                metadata=ChunkMetadata(
                    source=pdf_path.name,
                    doc_type=DocumentType.MANUAL,
                    title=title,
                    paragraph_no=str(page_idx),
                    tax_year=2568,
                ),
            )
        )
    return chunks


def chunk_manual_from_file(file_path: str | Path) -> list[Chunk]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if "order" in path.name.lower():
        reader = PdfReader(str(path))
        full_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        cleaned = clean_thai_text(full_text)
        return chunk_revenue_order(cleaned, source=path.name)

    return chunk_pnd90_manual(path)
