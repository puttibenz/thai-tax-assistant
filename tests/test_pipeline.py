import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_pipeline
from src.chunking.schema import Chunk


def test_pipeline_smoke(tmp_path):
    output_file = tmp_path / "test_chunks.jsonl"

    # 1. รัน pipeline โดยเขียนไฟล์ลง tmp_path
    chunks = run_pipeline(output_file=output_file)
    # 2. ต้องได้ chunk มากกว่า 0 รายการ
    assert len(chunks) > 0
    # 3. ต้องสร้างไฟล์ output จริง
    assert output_file.exists()
    # 4. Chunk IDs ต้องไม่ซ้ำกันเลยแม้แต่ตัวเดียว
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    # 5. ตรวจสอบว่า JSONL อ่านกลับมาเป็น Pydantic Chunk ได้สมบูรณ์
    lines = output_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == len(chunks)
    first_chunk = Chunk.model_validate_json(lines[0])
    assert first_chunk.chunk_id == chunks[0].chunk_id
