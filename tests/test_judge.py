import sys
from pathlib import Path
import json
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.evaluation.judge import JUDGE_SYSTEM_INSTRUCTION, TaxJudge


def test_judge_case_success():
    # 1. จำลอง Client และ JSON response
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = json.dumps(
        {
            "faithfulness": 1,
            "faithfulness_reason": "คำตอบอ้างอิงจาก Context ทั้งหมด",
            "correctness": 1,
            "correctness_reason": "ข้อสรุปตรงกับ Expected Answer",
        }
    )
    mock_client.models.generate_content.return_value = mock_response

    # 2. เรียกใช้งาน TaxJudge
    judge = TaxJudge(client=mock_client)
    res = judge.judge_case(
        question="เงินเดือนเป็นเงินได้ประเภทใด",
        context="[เอกสารที่ 1] มาตรา 40(1) เงินเดือนค่าจ้าง",
        generated_answer="เงินเดือนเป็นเงินได้ประเภทที่ 1 [ม. 40(1)]",
        expected_answer="เงินเดือนเป็นเงินได้ประเภทที่ 1 ตามมาตรา 40(1)",
    )

    # 3. Assertions
    assert res["faithfulness"] == 1
    assert res["correctness"] == 1
    assert "faithfulness_reason" in res
    assert "correctness_reason" in res

    # ตรวจสอบ Parameter ที่ส่งไปยัง API
    mock_client.models.generate_content.assert_called_once()
    _, kwargs = mock_client.models.generate_content.call_args
    assert kwargs["model"] == judge.model_name
    assert kwargs["config"].temperature == 0.0
    assert kwargs["config"].response_mime_type == "application/json"
    assert kwargs["config"].system_instruction == JUDGE_SYSTEM_INSTRUCTION
