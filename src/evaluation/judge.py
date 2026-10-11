import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

JUDGE_SYSTEM_INSTRUCTION = """คุณคือผู้พิพากษาประเมินผลระบบ AI ผู้ช่วยภาษีเงินได้บุคคลธรรมดา
หน้าที่ของคุณคือตรวจคำตอบของระบบอย่างเป็นกลาง ยึดตามหลักฐาน และไม่ลำเอียงตามความยาวของข้อความ (Verbosity Bias)
เกณฑ์การตัดสิน (0 หรือ 1 เท่านั้น):
1. faithfulness:
   - 1 = คำตอบทุกส่วนอิงจาก Context ที่ให้เท่านั้น ไม่มีการแต่งเติมข้อเท็จจริงภายนอก (หรือปฏิเสธอย่างถูกต้องเมื่อ Context ไม่เพียงพอ)
   - 0 = มีข้อมูล ข้อเท็จจริง หรือตัวเลขที่ไม่ได้ปรากฏใน Context (Hallucination)
2. correctness:
   - 1 = ข้อสรุปทางภาษีและตัวเลขสอดคล้องกับ Expected Answer ในสาระสำคัญ
   - 0 = ข้อสรุปผิดพลาด ขัดแย้งกับ Expected Answer หรือตอบไม่ตรงประเด็น
"""


class TaxJudge:
    def __init__(
        self,
        client: genai.Client | None = None,
        model_name: str = "gemini-3.7-flash",
    ):
        self.client = client or genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model_name = model_name

    def judge_case(
        self,
        question: str,
        context: str,
        generated_answer: str,
        expected_answer: str,
    ) -> dict:
        """ส่งคำตอบและบริบทให้ Judge ประเมิน คืนค่า dict ที่มี score และ reason"""
        prompt = f"""จงประเมินกรณีต่อไปนี้:
[คำถาม]: {question}
[บริบทอ้างอิงที่ส่งให้โมเดล]: {context}
[คำตอบจริงของโมเดล]: {generated_answer}
[คำตอบเฉลยที่คาดหวัง]: {expected_answer}
ส่งผลลัพธ์เป็น JSON ในรูปแบบ:
{{
  "faithfulness": 0 หรือ 1,
  "faithfulness_reason": "คำอธิบายสั้นๆ",
  "correctness": 0 หรือ 1,
  "correctness_reason": "คำอธิบายสั้นๆ"
}}
"""
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_INSTRUCTION,
                temperature=0.0,  # 0.0 เพื่อความคงที่และเที่ยงตรงสูงสุด
                response_mime_type="application/json",
            ),
        )

        try:
            data = json.loads(response.text or "{}")
            if isinstance(data, dict):
                return {
                    "faithfulness": int(data.get("faithfulness", 0)),
                    "faithfulness_reason": str(data.get("faithfulness_reason", "")),
                    "correctness": int(data.get("correctness", 0)),
                    "correctness_reason": str(data.get("correctness_reason", "")),
                }
        except Exception:  # noqa: BLE001, S110
            pass

        return {
            "faithfulness": 0,
            "faithfulness_reason": "Failed to parse judge JSON response",
            "correctness": 0,
            "correctness_reason": "Failed to parse judge JSON response",
        }
