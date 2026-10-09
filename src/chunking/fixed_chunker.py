from pathlib import Path

from src.chunking.schema import Chunk, ChunkMetadata, DocumentType


def chunk_fixed_text(
    text: str,
    source: str,
    doc_type: DocumentType,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly smaller than chunk_size ({chunk_size})"
        )

    chunks: list[Chunk] = []
    step = chunk_size - chunk_overlap
    source_stem = Path(source).stem

    start = 0
    idx = 1
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_slice = text[start:end].strip()

        if chunk_slice:
            chunks.append(
                Chunk(
                    chunk_id=f"fixed-{source_stem}-{idx:04d}",
                    text=chunk_slice,
                    metadata=ChunkMetadata(
                        source=source,
                        doc_type=doc_type,
                        tax_year=2568,
                    ),
                )
            )
            idx += 1

        start += step

    return chunks
