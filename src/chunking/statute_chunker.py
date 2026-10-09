import re
from pathlib import Path

import trafilatura

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType
from src.cleaning import clean_thai_text

ARTICLE_PATTERN = re.compile(
    r"(?:^|\n)\s*มาตรา\s+(\d+(?:\s*(?:ทวิ|ตรี|จัตวา|เบญจ|ฉ|สัตต|อัฏฐ|นว|ทศ))?)"
)
SUB_ARTICLE_PATTERN = re.compile(r"\n\s*(?=\(\d+\))")


def chunk_statute(text: str, source: str = "pit_general_info.html") -> list[Chunk]:
    chunks: list[Chunk] = []
    matches = list(ARTICLE_PATTERN.finditer(text))

    for i, match in enumerate(matches):
        art_no = match.group(1).strip()
        start = match.start()
        # ขอบเขตสิ้นสุด: จุดเริ่มต้นของมาตราถัดไป หรือจุดสิ้นสุดของข้อความทั้งหมด
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        art_text = text[start:end].strip()

        sub_parts = SUB_ARTICLE_PATTERN.split(art_text)

        clean_art_id = art_no.replace(" ", "_")

        if len(sub_parts) > 1:
            # sub_parts[0] คือหัวมาตรา/บทนำ เช่น "มาตรา 40 เงินได้พึงประเมินนั้น..."
            header = sub_parts[0].strip()
            for idx, part in enumerate(sub_parts[1:], start=1):
                enriched_text = f"[{header}]\n{part.strip()}"
                chunks.append(
                    Chunk(
                        chunk_id=f"rd-art-{clean_art_id}-p{idx}",
                        text=enriched_text,
                        metadata=ChunkMetadata(
                            source=source,
                            doc_type=DocumentType.STATUTE,
                            article_no=art_no,
                            paragraph_no=str(idx),
                            title=header.split("\n")[0][:100],
                        ),
                    )
                )
        else:
            chunks.append(
                Chunk(
                    chunk_id=f"rd-art-{clean_art_id}",
                    text=art_text,
                    metadata=ChunkMetadata(
                        source=source,
                        doc_type=DocumentType.STATUTE,
                        article_no=art_no,
                        title=art_text.split("\n")[0][:100],
                    ),
                )
            )
    return chunks


def chunk_statute_from_file(file_path: str | Path) -> list[Chunk]:
    """อ่านไฟล์ HTML ประมวลรัษฎากร -> สกัดข้อความ -> คลีน -> ตัดแบ่งเป็น Chunks"""
    path = Path(file_path)
    raw_html = path.read_text(encoding="utf-8")

    extracted = trafilatura.extract(raw_html) or ""
    if not extracted:
        return []

    cleaned = clean_thai_text(extracted)
    return chunk_statute(cleaned, source=path.name)
