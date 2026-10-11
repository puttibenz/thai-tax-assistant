import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from unittest.mock import MagicMock

from src.generation.generator import TaxGenerator
from src.generation.prompt import SYSTEM_INSTRUCTION


def test_tax_generator_success():
    # 1. จัดเตรียม mock_client
    mock_client = MagicMock()
    # กำหนดให้ models.generate_content คืนค่า object จำลองที่มี .text
    mock_response = MagicMock()
    mock_response.text = "คำตอบภาษี [ม. 40(1)]"
    mock_client.models.generate_content.return_value = mock_response
    # 2. เรียกใช้งาน TaxGenerator
    generator = TaxGenerator(client=mock_client)
    chunks = [
        {"article_no": "ม. 40(1)", "content": "เงินเดือน", "source": "ประมวลรัษฎากร"}
    ]
    ans = generator.generate("เงินเดือนต้องเสียภาษีไหม", chunks)
    # 3. Assertions
    assert ans == "คำตอบภาษี [ม. 40(1)]"
    mock_client.models.generate_content.assert_called_once()
    # ตรวจสอบว่าส่ง parameter ถูกต้อง (model, temperature, system_instruction)
    _, kwargs = mock_client.models.generate_content.call_args
    assert kwargs["model"] == "gemini-3.8-flash"
    assert kwargs["config"].temperature == 0.0
    assert kwargs["config"].system_instruction == SYSTEM_INSTRUCTION


def test_tax_generator_handles_api_exception():
    # จำลองกรณีเกิด Exception จาก API (เช่น Network หรือ Quota error)
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = Exception("API Error")
    generator = TaxGenerator(client=mock_client)
    ans = generator.generate("คำถาม", [])
    # ฟังก์ชันต้องไม่พัง (raise exception) แต่ต้องคืนค่า fallback "" อย่างปลอดภัย
    assert ans == ""
