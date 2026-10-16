import sys
from pathlib import Path
from unittest.mock import MagicMock

sys.path.append(str(Path(__file__).parent.parent))

from src.agent.loop import AgentLoop, parse_tool_call
from src.agent.tools import TaxTools, calculate_tax

# =====================================================================
# 1. Tests for parse_tool_call
# =====================================================================


def test_parse_tool_call_valid():
    text = """
    ผมคิดว่าต้องค้นหากฎหมายก่อนครับ
    <tool_call>
    {
        "name": "search_law",
        "arguments": {"query": "เงินได้ 40(1)", "year": 2568}
    }
    </tool_call>
    """
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "search_law"
    assert res["arguments"] == {"query": "เงินได้ 40(1)", "year": 2568}


def test_parse_tool_call_no_tag():
    text = "นี่คือคำตอบสรุปภาษีเงินได้บุคคลธรรมดา [ม. 40(1)] ไม่มีการเรียกเครื่องมือ"
    res = parse_tool_call(text)
    assert res is None


def test_parse_tool_call_raw_json():
    text = '{"name": "calculate_tax", "arguments": {"income_40_1": 500000, "income_other": 0, "deductions": 0}}'
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "calculate_tax"
    assert res["arguments"]["income_40_1"] == 500000


def test_parse_tool_call_markdown():
    text = """```json
    {"name": "calculate_tax", "arguments": {"income_40_1": 500000}}
    ```"""
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "calculate_tax"
    assert res["arguments"]["income_40_1"] == 500000


def test_parse_tool_call_invalid_json():
    text = "<tool_call>{invalid json}</tool_call>"
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "__error__"
    assert "JSONDecodeError" in res["arguments"]["error"]


def test_parse_tool_call_repaired_missing_quote():
    # ทดสอบกรณี SLM ลืมปิด quote หลังชื่อตัวแปร เช่น "income_40_1: 840000
    text = '<tool_call>{"name": "calculate_tax", "arguments": {"income_40_1: 840000, "other_income": 260000}}</tool_call>'
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "calculate_tax"
    assert res["arguments"]["income_40_1"] == 840000
    assert res["arguments"]["other_income"] == 260000


def test_parse_tool_call_repaired_trailing_comma():
    # ทดสอบกรณี SLM ใส่ trailing comma ก่อนปิดปีกกา
    text = '<tool_call>{"name": "calculate_tax", "arguments": {"income_40_1": 840000,}}</tool_call>'
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "calculate_tax"
    assert res["arguments"]["income_40_1"] == 840000


def test_parse_tool_call_repaired_single_quotes():
    # ทดสอบกรณี SLM ใช้ single quotes
    text = "<tool_call>{'name': 'get_article', 'arguments': {'article_no': 'ม. 42'}}</tool_call>"
    res = parse_tool_call(text)
    assert res is not None
    assert res["name"] == "get_article"
    assert res["arguments"]["article_no"] == "ม. 42"


# =====================================================================
# 2. Tests for AgentLoop
# =====================================================================


def test_agent_loop_direct_answer():
    mock_model = MagicMock(return_value="คำตอบโดยไม่ต้องเรียก Tool [ม. 40]")
    loop = AgentLoop(
        model_callable=mock_model, max_iterations=3, enable_guardrails=False
    )

    result = loop.run("ภาษีคืออะไร")

    assert result["finish_reason"] == "stop"
    assert result["iterations"] == 1
    assert result["answer"] == "คำตอบโดยไม่ต้องเรียก Tool [ม. 40]"
    mock_model.assert_called_once()


def test_agent_loop_tool_execution_and_stop():
    # รอบแรก: โมเดลเรียก calculate_tax
    # รอบสอง: โมเดลสรุปคำตอบ
    responses = [
        '<tool_call>{"name": "calculate_tax", "arguments": {"income_40_1": 300000}}</tool_call>',
        "ภาษีที่คุณต้องจ่ายคำนวณได้ 0 บาท [ม. 40(1)]",
    ]
    mock_model = MagicMock(side_effect=responses)

    tools = {"calculate_tax": calculate_tax}
    loop = AgentLoop(
        model_callable=mock_model,
        tools=tools,
        max_iterations=4,
        enable_guardrails=False,
    )

    result = loop.run("เงินเดือนทั้งปี 300,000 เสียภาษีเท่าไร")

    assert result["finish_reason"] == "stop"
    assert result["iterations"] == 2
    assert "ภาษีที่คุณต้องจ่ายคำนวณได้ 0 บาท" in result["answer"]
    assert mock_model.call_count == 2
    # ตรวจสอบว่ามีข้อความจาก Tool ถูก feed back ในรอบที่สอง
    assert any(m.get("role") == "tool" for m in result["messages"])


def test_agent_loop_handles_unknown_tool():
    responses = [
        '<tool_call>{"name": "non_existent_tool", "arguments": {}}</tool_call>',
        "ขออภัย ไม่สามารถค้นหาข้อมูลได้",
    ]
    mock_model = MagicMock(side_effect=responses)

    loop = AgentLoop(
        model_callable=mock_model,
        tools={},
        max_iterations=3,
        enable_guardrails=False,
    )
    result = loop.run("ทดสอบ tool ที่ไม่มี")

    assert result["finish_reason"] == "stop"
    assert any(
        "Tool 'non_existent_tool' not found" in m.get("content", "")
        for m in result["messages"]
    )


def test_agent_loop_max_iterations_forced_answer():
    # โมเดลเรียก tool ไม่ยอมหยุด จนชนเพดาน max_iterations
    infinite_tool_call = '<tool_call>{"name": "mock_tool", "arguments": {}}</tool_call>'
    forced_final_answer = "สรุปคำตอบสุดท้ายเมื่อชนเพดานโควตา"
    responses = [
        infinite_tool_call,
        infinite_tool_call,
        infinite_tool_call,
        forced_final_answer,
    ]
    mock_model = MagicMock(side_effect=responses)

    tools = {"mock_tool": lambda: "ผลลัพธ์"}
    loop = AgentLoop(
        model_callable=mock_model,
        tools=tools,
        max_iterations=3,
        enable_guardrails=False,
    )

    result = loop.run("คำถามที่ทำให้ loop นาน")

    assert result["finish_reason"] == "max_iterations"
    assert result["iterations"] == 3
    assert result["answer"] == forced_final_answer
    # call count = 3 รอบปกติ + 1 รอบ forced
    assert mock_model.call_count == 4


# =====================================================================
# 3. Tests for Deterministic Tax Calculator (3 Manual Cases)
# =====================================================================


def test_calculate_tax_case_a_salary_only():
    """Case A: เงินเดือนอย่างเดียว 500,000 บาท
    - เงินได้ 40(1) = 500,000
    - หักค่าใช้จ่าย 50% สูงสุด = 100,000 (เหลือ 400,000)
    - หักลดหย่อนส่วนตัว = 60,000
    - เงินได้สุทธิ = 340,000
    - ภาษี:
      * 0 - 150,000 (0%) = 0
      * 150,001 - 300,000 (5%) = 7,500
      * 300,001 - 340,000 (10% ของ 40,000) = 4,000
      * รวมภาษี = 11,500 บาท
    """
    res = calculate_tax(income_40_1=500000.0)
    assert res["expense_deducted"] == 100000.0
    assert res["total_deductions"] == 60000.0
    assert res["net_taxable_income"] == 340000.0
    assert res["tax_method_1_progressive"] == 11500.0
    assert res["final_tax_payable"] == 11500.0


def test_calculate_tax_case_b_salary_and_freelance():
    """Case B: เงินเดือน 300,000 + รายได้ฟรีแลนซ์ 200,000
    - เงินได้ 40(1) = 300,000 -> หัก คชจ 50% = 100,000 (เหลือ 200,000)
    - เงินได้อื่น = 200,000 (ไม่มี คชจ เพิ่มเติมใน baseline mock)
    - ลดหย่อนส่วนตัว = 60,000
    - เงินได้สุทธิ = 340,000 -> ภาษีวิธีที่ 1 = 11,500
    - ภาษีวิธีที่ 2: 200,000 x 0.5% = 1,000 บาท (ไม่เกิน 5,000 ได้รับยกเว้น)
    - ภาษีที่ต้องชำระ = 11,500 บาท
    """
    res = calculate_tax(income_40_1=300000.0, other_income=200000.0)
    assert res["net_taxable_income"] == 340000.0
    assert res["tax_method_1_progressive"] == 11500.0
    assert res["tax_method_2_min_tax"] == 0.0  # ได้รับยกเว้นเพราะ <= 5,000
    assert res["final_tax_payable"] == 11500.0


def test_calculate_tax_case_c_with_multiple_deductions():
    """Case C: เงินเดือน 600,000 + ประกันสังคม 9,000 + กองทุนสำรองเลี้ยงชีพ 20,000
    - เงินได้ 40(1) = 600,000 -> หัก คชจ 100,000 (เหลือ 500,000)
    - ลดหย่อน: 60,000 (ส่วนตัว) + 9,000 (ปกส.) + 20,000 (กสล.) = 89,000
    - เงินได้สุทธิ = 500,000 - 89,000 = 411,000
    - ภาษี:
      * 0 - 150,000 = 0
      * 150,001 - 300,000 (5%) = 7,500
      * 300,001 - 411,000 (10% ของ 111,000) = 11,100
      * รวม = 18,600 บาท
    """
    res = calculate_tax(
        income_40_1=600000.0,
        social_security=9000.0,
        provident_fund=20000.0,
    )
    assert res["total_deductions"] == 89000.0
    assert res["net_taxable_income"] == 411000.0
    assert res["tax_method_1_progressive"] == 18600.0
    assert res["final_tax_payable"] == 18600.0


def test_calculate_tax_case_d_section_42_bis_pooling():
    """Case D: เงินเดือน 80,000 (40(1)) + ค่านายหน้า 60,000 (40(2))
    - เงินได้รวม 40(1)+(2) = 140,000
    - หักค่าใช้จ่ายเหมา 50% = 70,000 บาท (ไม่เกิน 100,000 ตาม ม. 42 ทวิ [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ])
    - เหลือเงินได้หลังหักค่าใช้จ่าย = 70,000 บาท
    - หักลดหย่อนส่วนตัว = 60,000 บาท
    - เงินได้สุทธิ = 10,000 บาท
    - ภาษีวิธีที่ 1 = 0 บาท
    - ภาษีวิธีที่ 2: 40(2)-(8) รวม 60,000 (< 120,000) -> 0 บาท
    - ภาษีที่ต้องชำระ = 0 บาท
    """
    res = calculate_tax(income_40_1=80000.0, income_40_2=60000.0)
    assert res["total_income"] == 140000.0
    assert res["expense_deducted"] == 70000.0
    assert res["total_deductions"] == 60000.0
    assert res["net_taxable_income"] == 10000.0
    assert res["final_tax_payable"] == 0.0


def test_tax_tools_search_and_get():
    tools = TaxTools()
    # ตรวจสอบ get_tools_map
    tool_map = tools.get_tools_map()
    assert "calculate_tax" in tool_map
    assert "search_law" in tool_map
    assert "get_article" in tool_map
    assert "check_effective_date" in tool_map


def test_tax_tools_search_law_with_bm25_retriever():
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = [
        {
            "chunk_id": "c1",
            "score": 10.5,
            "text": "มาตรา 42 (11) รางวัลสลากกินแบ่งรัฐบาล ได้รับยกเว้นไม่ต้องรวมคำนวณ",
            "metadata": {
                "article_no": "42",
                "source": "ประมวลรัษฎากร",
                "tax_year": 2568,
            },
        }
    ]

    tools = TaxTools(retriever=mock_retriever)
    results = tools.search_law("สลากกินแบ่ง", top_k=2)

    mock_retriever.search.assert_called_once_with("สลากกินแบ่ง", limit=2)
    assert len(results) == 1
    assert results[0]["article_no"] == "42"
    assert results[0]["source"] == "ประมวลรัษฎากร"
    assert "สลากกินแบ่ง" in results[0]["text"]
