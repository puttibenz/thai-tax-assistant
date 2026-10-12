import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.append(str(Path(__file__).parent.parent))

from src.generation.prompt import (
    REFUSAL_INSUFFICIENT_CONTEXT,
    SYSTEM_INSTRUCTION,
    build_grounded_gen_prompt,
    build_refusal_gen_prompt,
    build_user_prompt,
    format_context_chunk,
    format_context_chunks,
)
from src.generation.synthetic import SyntheticDataGenerator


def test_build_grounded_gen_prompt():
    context = "มาตรา 40(1) เงินเดือน"
    prompt = build_grounded_gen_prompt(context)
    assert context in prompt
    assert "คุณคือผู้เชี่ยวชาญด้านภาษี" in prompt
    assert "question" in prompt
    assert "answer" in prompt


def test_build_refusal_gen_prompt():
    context = "มาตรา 40(1) เงินเดือน"
    prompt = build_refusal_gen_prompt(context)
    assert context in prompt
    assert REFUSAL_INSUFFICIENT_CONTEXT in prompt


def test_clean_and_parse_json_valid():
    generator = SyntheticDataGenerator(client=MagicMock(), chunks_path="dummy.jsonl")
    raw_text = '{"question": "เงินเดือนหักค่าใช้จ่ายอย่างไร", "answer": "หักตาม ม. 40(1)"}'
    parsed = generator._clean_and_parse_json(raw_text)
    assert parsed is not None
    assert parsed["question"] == "เงินเดือนหักค่าใช้จ่ายอย่างไร"
    assert parsed["answer"] == "หักตาม ม. 40(1)"


def test_clean_and_parse_json_markdown_wrapped():
    generator = SyntheticDataGenerator(client=MagicMock(), chunks_path="dummy.jsonl")
    raw_text = '```json\n{"question": "คำถาม", "answer": "คำตอบ [ม. 40]"}\n```'
    parsed = generator._clean_and_parse_json(raw_text)
    assert parsed is not None
    assert parsed["question"] == "คำถาม"
    assert parsed["answer"] == "คำตอบ [ม. 40]"


def test_clean_and_parse_json_markdown_with_surrounding_text():
    generator = SyntheticDataGenerator(client=MagicMock(), chunks_path="dummy.jsonl")
    raw_text = 'Here is the JSON:\n```json\n{"question": "คำถามรอบนอก", "answer": "คำตอบรอบนอก [ม. 40]"}\n```\nHope it helps!'
    parsed = generator._clean_and_parse_json(raw_text)
    assert parsed is not None
    assert parsed["question"] == "คำถามรอบนอก"
    assert parsed["answer"] == "คำตอบรอบนอก [ม. 40]"


def test_clean_and_parse_json_invalid():
    generator = SyntheticDataGenerator(client=MagicMock(), chunks_path="dummy.jsonl")
    assert generator._clean_and_parse_json("invalid json string") is None
    assert generator._clean_and_parse_json('{"question": "no answer"}') is None


def test_format_to_sharegpt():
    generator = SyntheticDataGenerator(client=MagicMock(), chunks_path="dummy.jsonl")
    chunk = {
        "chunk_id": "rd-art-40",
        "text": "ข้อความมาตรา 40",
        "metadata": {"article_no": "40"},
    }
    qa_data = {"question": "คำถามภาษี", "answer": "คำตอบภาษี [ม. 40]"}

    formatted = generator.format_to_sharegpt(chunk, qa_data, behavior_type="grounded")

    assert "messages" in formatted
    messages = formatted["messages"]
    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_INSTRUCTION
    assert messages[1]["role"] == "user"
    assert "ข้อความมาตรา 40" in messages[1]["content"]
    assert "คำถามภาษี" in messages[1]["content"]
    assert messages[2]["role"] == "assistant"
    assert messages[2]["content"] == "คำตอบภาษี [ม. 40]"

    metadata = formatted["metadata"]
    assert metadata["chunk_id"] == "rd-art-40"
    assert metadata["article_no"] == "40"
    assert metadata["behavior_type"] == "grounded"
    assert metadata["generator_model"] == generator.model_name


def test_generate_loop_with_mock(tmp_path):
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = '{"question": "คำถามสุ่ม", "answer": "คำตอบสุ่ม [ม. 40]"}'
    mock_client.models.generate_content.return_value = mock_response

    output_file = tmp_path / "synthetic_raw.jsonl"
    generator = SyntheticDataGenerator(
        client=mock_client,
        output_path=str(output_file),
    )
    generator.chunks = [
        {
            "chunk_id": "test-1",
            "text": "ตัวอย่างมาตรา 40",
            "metadata": {"article_no": "40"},
        }
    ]

    count = generator.generate(
        num_samples=3, refusal_ratio=0.3, seed=42, delay_seconds=0
    )

    assert count == 3
    assert output_file.exists()

    with open(output_file, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]

    assert len(lines) == 3
    assert lines[0]["messages"][0]["role"] == "system"
    assert lines[0]["messages"][2]["content"] == "คำตอบสุ่ม [ม. 40]"


def test_prompt_context_formatting():
    chunks = [
        {
            "text": "ข้อความที่ 1",
            "metadata": {"article_no": "40(1)", "source": "ประมวลรัษฎากร"},
        },
        {
            "content": "ข้อความที่ 2",
            "article_no": "47",
            "source": "คู่มือยื่นแบบ",
        },
    ]

    formatted_single = format_context_chunk(chunks[0], index=1)
    assert "[เอกสารที่ 1] มาตรา: 40(1)" in formatted_single
    assert "ข้อความที่ 1" in formatted_single

    formatted_all = format_context_chunks(chunks)
    assert "[เอกสารที่ 1]" in formatted_all
    assert "[เอกสารที่ 2]" in formatted_all

    empty_context = format_context_chunks([])
    assert empty_context == "(ไม่มีเอกสารอ้างอิงที่เกี่ยวข้อง)"

    user_prompt = build_user_prompt("ถามเรื่องภาษี", chunks)
    assert "บริบทเอกสารอ้างอิง:" in user_prompt
    assert "คำถาม:\nถามเรื่องภาษี" in user_prompt
