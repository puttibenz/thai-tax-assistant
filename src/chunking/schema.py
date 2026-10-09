from enum import Enum

from pydantic import BaseModel


class DocumentType(str, Enum):
    STATUTE = "statute"  # ประมวลรัษฎากร
    MANUAL = "manual"  # คู่มือ ภ.ง.ด. 90
    ORDER = "order"  # คำสั่งกรมสรรพากร


class LawStatus(str, Enum):
    ACTIVE = "active"
    AMENDED = "amended"
    REPEALED = "repealed"


class ChunkMetadata(BaseModel):
    source: str
    doc_type: DocumentType
    title: str | None = None
    article_no: str | None = None
    paragraph_no: str | None = None
    tax_year: int = 2568
    effective_date: str | None = None
    status: LawStatus = LawStatus.ACTIVE


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata
