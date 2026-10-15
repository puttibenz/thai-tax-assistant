import json
import re
from collections.abc import Callable
from typing import Any


def parse_tool_call(text: str) -> dict[str, Any] | None:
    """แกะข้อความเพื่อหาและแปลง <tool_call> JSON หรือ raw tool call JSON เป็น Python dictionary.

    Args:
        text: ข้อความที่โมเดลส่งกลับมา

    Returns:
        dict: {"name": str, "arguments": dict} ถ้าพบและ parse สำเร็จ
        dict: {"name": "__error__", "arguments": {...}} ถ้า JSON ผิดพลาด
        None: ถ้าไม่พบ Tool Call
    """
    raw_content = None

    # 1. ลองค้นหาด้วยแท็ก <tool_call>...</tool_call>
    pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        raw_content = match.group(1).strip()
    else:
        # 2. ลองค้นหาด้วย Markdown JSON codeblock เช่น ```json { ... } ```
        md_pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
        md_match = re.search(md_pattern, text, re.DOTALL)
        if md_match:
            raw_content = md_match.group(1).strip()
        else:
            # 3. ลองค้นหา Raw JSON object ด้วย outermost braces { ... } เพื่อรองรับ nested dict
            first_idx = text.find("{")
            last_idx = text.rfind("}")
            if first_idx != -1 and last_idx != -1 and last_idx > first_idx:
                candidate = text[first_idx : last_idx + 1].strip()
                if '"name"' in candidate:
                    raw_content = candidate

    if not raw_content:
        return None

    try:
        parsed = json.loads(raw_content)
        if isinstance(parsed, dict) and "name" in parsed:
            arguments = parsed.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:  # noqa: BLE001
                    arguments = {"raw": arguments}
            return {
                "name": parsed["name"],
                "arguments": arguments if isinstance(arguments, dict) else {},
            }
        return {
            "name": "__error__",
            "arguments": {
                "error": "Format must be an object with 'name' and 'arguments'",
                "raw": raw_content,
            },
        }
    except json.JSONDecodeError as e:
        return {
            "name": "__error__",
            "arguments": {"error": f"JSONDecodeError: {e}", "raw": raw_content},
        }


AGENT_SYSTEM_PROMPT = """คุณคือผู้เชี่ยวชาญให้คำแนะนำภาษีเงินได้บุคคลธรรมดาของไทย ประจำปีภาษี 2568 (ThaiTax Agent)
คุณมีเครื่องมือช่วยเหลือ (Tools) สำหรับค้นหาข้อกฎหมายและคำนวณภาษีอย่างแม่นยำ

รายการเครื่องมือที่ใช้งานได้:
1. `calculate_tax(income_40_1: float = 0.0, income_40_2: float = 0.0, other_income: float = 0.0, deductions: float = 60000.0)`: คำนวณภาษีเงินได้บุคคลธรรมดาแบบ deterministic (40(1) และ 40(2) รวมหักค่าใช้จ่ายเหมา 50% ไม่เกิน 100,000 บาท ตาม ม. 42 ทวิ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ])
2. `search_law(query: str, year: int = 2568)`: ค้นหาตัวบทกฎหมายและคำแนะนำสรรพากรที่เกี่ยวข้อง
3. `get_article(article_no: str)`: ดึงตัวบทมาตราฉบับเต็มเมื่อทราบเลขมาตรา เช่น 'ม. 40(1)' หรือ 'ม. 47'
4. `check_effective_date(article_no: str, year: int = 2568)`: ตรวจสอบสถานะและวันมีผลบังคับใช้ของกฎหมาย

วิธีเรียกใช้เครื่องมือ:
หากต้องการเรียกใช้เครื่องมือ ให้ตอบกลับด้วยรูปแบบ JSON นี้เท่านั้น (ห้ามพิมพ์ข้อความเกริ่นนำหรือคำอธิบายใดๆ ทั้งสิ้น):
<tool_call>
{"name": "calculate_tax", "arguments": {"income_40_1": 500000, "other_income": 0}}
</tool_call>

กฎเหล็ก:
1. หากคำถามมีตัวเลขรายได้หรือต้องการคำนวณภาษี ต้องเรียกใช้ `calculate_tax` ก่อนเสมอ ห้ามคำนวณหรือเดาตัวเลขเองเด็ดขาด
2. ในรอบที่เรียกใช้เครื่องมือ ห้ามพิมพ์ข้อความภาษาไทย ให้ส่งเฉพาะแท็ก <tool_call> เท่านั้น
3. เมื่อได้รับผลลัพธ์จากเครื่องมือใน <tool_response> แล้ว จึงสรุปคำตอบให้ผู้ใช้เป็นภาษาไทยอย่างละเอียด พร้อมอ้างอิงมาตราในรูปแบบ [ม. XX]"""


class AgentLoop:
    """Vanilla Agent Loop ขับเคลื่อนกระบวนการคิดและเรียกใช้เครื่องมือ (Tool Calling)."""

    def __init__(
        self,
        model_callable: Callable[[list[dict[str, str]]], str],
        tools: dict[str, Callable[..., Any]] | None = None,
        system_prompt: str = AGENT_SYSTEM_PROMPT,
        max_iterations: int = 4,
    ):
        """กำหนดค่าเริ่มต้น AgentLoop.

        Args:
            model_callable: ฟังก์ชันที่รับ list ของ messages แล้วส่งกลับ response string
            tools: Dictionary จับคู่ชื่อ tool กับฟังก์ชัน callable
            system_prompt: ข้อความ System Instruction
            max_iterations: จำนวนรอบสูงสุดที่อนุญาตให้เรียก Tool
        """
        self.model_callable = model_callable
        self.tools = tools or {}
        self.system_prompt = system_prompt
        self.max_iterations = max_iterations

    def run(self, query: str) -> dict[str, Any]:
        """ประมวลผลคำถามผู้ใช้ผ่านวงรอบ Agent Loop.

        Args:
            query: คำถามจากผู้ใช้

        Returns:
            dict ที่ประกอบด้วย answer, messages, iterations, finish_reason
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": query},
        ]

        for iteration in range(self.max_iterations):
            # 1. ส่ง messages ให้โมเดล Generate ข้อความ
            assistant_response = self.model_callable(messages)
            messages.append({"role": "assistant", "content": assistant_response})

            # 2. ตรวจสอบว่ามีการเรียกใช้ Tool หรือไม่
            tool_call = parse_tool_call(assistant_response)

            # กรณีที่ 1: ไม่พบ Tool Call -> โมเดลสรุปคำตอบสุดท้ายแล้ว
            if not tool_call:
                return {
                    "answer": assistant_response,
                    "messages": messages,
                    "iterations": iteration + 1,
                    "finish_reason": "stop",
                }

            # กรณีที่ 2: พบ Tool Call -> จัดการ execute
            tool_name = tool_call.get("name", "")
            tool_args = tool_call.get("arguments", {})

            if tool_name == "__error__":
                tool_output = f"Error in tool_call syntax: {tool_args.get('error')}. Please re-format with valid JSON."
            elif tool_name in self.tools:
                try:
                    tool_fn = self.tools[tool_name]
                    result = tool_fn(**tool_args)
                    if isinstance(result, dict) and "summary" in result:
                        tool_output = f"{result['summary']}\n\n[ตัวเลขภาษีสุทธิที่ต้องชำระ: {result['final_tax_payable']:,.2f} บาท]"
                    elif isinstance(result, (dict, list)):
                        tool_output = json.dumps(result, ensure_ascii=False)
                    else:
                        tool_output = str(result)
                except Exception as e:  # noqa: BLE001
                    tool_output = f"Error executing tool '{tool_name}': {e}"
            else:
                tool_output = f"Error: Tool '{tool_name}' not found. Available tools: {list(self.tools.keys())}"

            # 3. นำผลลัพธ์ใส่กลับเข้าไปในบริบท
            tool_message = {
                "role": "tool",
                "content": f"<tool_response>\n{tool_output}\n</tool_response>",
            }
            messages.append(tool_message)

        # กรณีที่ 3: วนลูปครบ max_iterations แต่ยังไม่ยอมสรุปคำตอบ
        forced_prompt = (
            "คุณใช้โควตาเรียกใช้เครื่องมือครบจำนวนสูงสุดแล้ว "
            "กรุณาสรุปคำตอบสุดท้ายจากข้อมูลที่มีอยู่ หรือตอบปฏิเสธหากข้อมูลไม่เพียงพอ"
        )
        messages.append({"role": "user", "content": forced_prompt})

        final_response = self.model_callable(messages)
        messages.append({"role": "assistant", "content": final_response})

        return {
            "answer": final_response,
            "messages": messages,
            "iterations": self.max_iterations,
            "finish_reason": "max_iterations",
        }
