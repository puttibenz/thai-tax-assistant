import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.generation.filter import SyntheticDataFilter
from src.generation.prompt import REFUSAL_INSUFFICIENT_CONTEXT, SYSTEM_INSTRUCTION


def test_filter_schema_validation():
    data_filter = SyntheticDataFilter(eval_paths=[])
    # ขาด messages หรือ messages สั้นเกินไป
    assert not data_filter.filter_record({})[0]
    assert not data_filter.filter_record({"messages": [{"role": "user"}]})[0]


def test_leakage_detection(tmp_path):
    # สร้าง eval file จำลอง
    eval_file = tmp_path / "test.jsonl"
    with open(eval_file, "w", encoding="utf-8") as f:
        f.write(json.dumps({"question": "เงินได้ประเภท 40(1) มีอะไรบ้าง"}) + "\n")

    data_filter = SyntheticDataFilter(
        eval_paths=[str(eval_file)], similarity_threshold=0.8
    )

    # 1. คำถามที่คล้ายมาก (เกิน threshold)
    is_leak, ratio, _ = data_filter.check_leakage("เงินได้ประเภท 40(1) มีอะไรบ้างครับ")
    assert is_leak
    assert ratio >= 0.8

    # 2. คำถามคนละเรื่อง
    is_leak2, ratio2, _ = data_filter.check_leakage("การหักลดหย่อนบุตรได้กี่คน")
    assert not is_leak2
    assert ratio2 < 0.8


def test_validate_grounded_sample():
    data_filter = SyntheticDataFilter(eval_paths=[])

    # Case A: ผ่านฉลุย (มี citation [ม. 40(1)])
    valid_record = {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": "บริบท:\n...\n\nคำถาม:\nเงินเดือนหักค่าใช้จ่ายอย่างไร",
            },
            {"role": "assistant", "content": "เงินเดือนหักตาม [ม. 40(1)]"},
        ],
        "metadata": {"behavior_type": "grounded"},
    }
    passed, reason = data_filter.filter_record(valid_record)
    assert passed
    assert reason == "passed"

    # Case B: ตก เพราะไม่มี citation
    no_citation_record = {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": "บริบท:\n...\n\nคำถาม:\nเงินเดือนหักค่าใช้จ่ายอย่างไร",
            },
            {
                "role": "assistant",
                "content": "เงินเดือนหักได้ 50% แต่ไม่เกินหนึ่งแสนบาท",
            },
        ],
        "metadata": {"behavior_type": "grounded"},
    }
    passed_b, reason_b = data_filter.filter_record(no_citation_record)
    assert not passed_b
    assert reason_b == "missing_citation"


def test_validate_refusal_sample():
    data_filter = SyntheticDataFilter(eval_paths=[])

    # Case A: คำตอบปฏิเสธถูกต้อง
    valid_refusal = {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": "บริบท:\n...\n\nคำถาม:\nภาษีนิติบุคคลเสียกี่เปอร์เซ็นต์",
            },
            {"role": "assistant", "content": REFUSAL_INSUFFICIENT_CONTEXT},
        ],
        "metadata": {"behavior_type": "refusal"},
    }
    passed, reason = data_filter.filter_record(valid_refusal)
    assert passed
    assert reason == "passed"

    # Case B: คำตอบปฏิเสธผิด มีการอ้างมาตรา
    refusal_with_cite = {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": "บริบท:\n...\n\nคำถาม:\nภาษีนิติบุคคลเสียกี่เปอร์เซ็นต์",
            },
            {
                "role": "assistant",
                "content": f"{REFUSAL_INSUFFICIENT_CONTEXT} ตาม [ม. 65]",
            },
        ],
        "metadata": {"behavior_type": "refusal"},
    }
    passed_b, reason_b = data_filter.filter_record(refusal_with_cite)
    assert not passed_b
    assert reason_b == "refusal_contains_citation"


def test_filter_file_execution(tmp_path):
    in_file = tmp_path / "raw.jsonl"
    out_file = tmp_path / "filtered.jsonl"

    good_record = {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": "บริบท:\n...\n\nคำถาม:\nคำถามที่ดี"},
            {"role": "assistant", "content": "คำตอบที่ดี [ม. 47]"},
        ],
        "metadata": {"behavior_type": "grounded"},
    }
    bad_record = {
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": "บริบท:\n...\n\nคำถาม:\nคำถามที่เสีย"},
            {"role": "assistant", "content": "ไม่มีมาตราเลย"},
        ],
        "metadata": {"behavior_type": "grounded"},
    }

    with open(in_file, "w", encoding="utf-8") as f:
        f.write(json.dumps(good_record, ensure_ascii=False) + "\n")
        f.write(json.dumps(bad_record, ensure_ascii=False) + "\n")

    data_filter = SyntheticDataFilter(eval_paths=[])
    stats = data_filter.filter_file(str(in_file), str(out_file))

    assert stats["total"] == 2
    assert stats["passed"] == 1
    assert stats["dropped_quality"] == 1
    assert stats["pass_rate"] == 50.0

    with open(out_file, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    assert len(lines) == 1
    assert lines[0]["messages"][2]["content"] == "คำตอบที่ดี [ม. 47]"
