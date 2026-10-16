"""Tests for ExecutionTracer and Observability Tracing."""

import json
import time
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.agent.guardrails import LEGAL_DISCLAIMER
from src.agent.loop import AgentLoop
from src.serving.app import app, get_agent_loop
from src.serving.schemas import TraceInfo
from src.serving.tracing import ExecutionTracer


def test_tracer_measure_phases():
    """ExecutionTracer ต้องจับเวลาในแต่ละ Phase ได้ถูกต้องและสะสมค่าได้."""
    tracer = ExecutionTracer()

    with tracer.measure("guardrail_pre"):
        time.sleep(0.01)

    with tracer.measure("llm"):
        time.sleep(0.015)

    with tracer.measure("tool"):
        time.sleep(0.01)

    with tracer.measure("guardrail_post"):
        time.sleep(0.005)

    trace = tracer.build_trace()
    assert isinstance(trace, TraceInfo)
    assert trace.latency_breakdown.guardrail_pre_ms >= 5.0
    assert trace.latency_breakdown.llm_ms >= 10.0
    assert trace.latency_breakdown.tool_ms >= 5.0
    assert trace.latency_breakdown.guardrail_post_ms >= 2.0
    assert trace.latency_breakdown.total_ms >= 30.0


def test_tracer_record_tools_and_tokens():
    """ExecutionTracer ต้องบันทึก ToolTrace และ TokenUsage ได้อย่างถูกต้อง."""
    tracer = ExecutionTracer()

    tracer.record_tool(
        tool_name="calculate_tax",
        arguments={"income_40_1": 600000},
        latency_ms=12.5,
        status="success",
    )
    tracer.record_tool(
        tool_name="search_law",
        arguments={"query": "เงินเดือน"},
        latency_ms=8.2,
        status="success",
    )

    tracer.record_tokens(prompt_tokens=150, completion_tokens=50)
    tracer.estimate_and_record_tokens("คำถามภาษาไทย", "คำตอบสั้นๆ")

    trace = tracer.build_trace()
    assert len(trace.tool_traces) == 2
    assert trace.tool_traces[0].tool_name == "calculate_tax"
    assert trace.tool_traces[0].arguments == {"income_40_1": 600000}
    assert trace.tool_traces[0].latency_ms == 12.5
    assert trace.tool_traces[1].tool_name == "search_law"

    assert trace.token_usage.prompt_tokens >= 150
    assert trace.token_usage.completion_tokens >= 50
    assert (
        trace.token_usage.total_tokens
        == trace.token_usage.prompt_tokens + trace.token_usage.completion_tokens
    )


def test_tracer_log_jsonl(tmp_path: Path):
    """ExecutionTracer ต้องบันทึกผลลงไฟล์ JSONL ได้โดยไม่มี Error."""
    tracer = ExecutionTracer()
    tracer.record_tokens(10, 20)
    tracer.record_tool("test_tool", {"arg": 1}, 5.0)

    log_file = tmp_path / "traces_test.jsonl"
    tracer.log_trace(filepath=str(log_file))

    assert log_file.exists()
    with open(log_file, encoding="utf-8") as f:
        lines = f.readlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert "trace_id" in record
        assert "latency_breakdown" in record
        assert "token_usage" in record
        assert len(record["tool_traces"]) == 1


def test_agent_loop_with_tracer():
    """AgentLoop.run เมื่อส่ง tracer เข้าไป ต้องคืนผลลัพธ์พร้อม TraceInfo."""
    mock_model = MagicMock(
        return_value="เงินเดือนหักค่าลดหย่อนส่วนตัวได้ 60,000 บาท ตาม [ม. 40(1)] และ [ม. 47(1)(ก)]"
    )
    loop = AgentLoop(
        model_callable=mock_model,
        tools={},
        enable_guardrails=True,
    )

    tracer = ExecutionTracer()
    result = loop.run("เงินเดือน 50,000 บาท หักลดหย่อนได้เท่าไหร่?", tracer=tracer)

    assert "trace" in result
    trace = result["trace"]
    assert trace is not None
    assert trace.latency_breakdown.guardrail_pre_ms >= 0.0
    assert trace.latency_breakdown.llm_ms >= 0.0
    assert trace.token_usage.total_tokens > 0


def test_api_query_returns_trace():
    """API Endpoint /v1/query ต้องส่ง trace กลับมาใน QueryResponse."""
    mock_loop = MagicMock(spec=AgentLoop)
    tracer = ExecutionTracer()
    tracer.record_tool("calculate_tax", {"income": 100000}, 10.0)
    built_trace = tracer.build_trace(total_ms=45.0)

    mock_loop.run.return_value = {
        "answer": f"เงินเดือนหักลดหย่อนได้ 60,000 บาท ตาม ม. 40(1){LEGAL_DISCLAIMER}",
        "finish_reason": "stop",
        "guardrail": {
            "passed": True,
            "action": "allow",
            "citations": ["40(1)"],
        },
        "session_chunks": [{"article_no": "40(1)", "content": "..."}],
        "trace": built_trace,
    }

    app.dependency_overrides[get_agent_loop] = lambda: mock_loop
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/v1/query",
                json={"query": "เงินเดือนหักลดหย่อนได้เท่าไหร่?", "tax_year": 2568},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert "trace" in data
            assert data["trace"] is not None
            assert "trace_id" in data["trace"]
            assert "latency_breakdown" in data["trace"]
            assert "token_usage" in data["trace"]
            assert len(data["trace"]["tool_traces"]) == 1
            assert data["trace"]["tool_traces"][0]["tool_name"] == "calculate_tax"
    finally:
        app.dependency_overrides.clear()


def test_api_article_endpoint():
    """API Endpoint /v1/articles/{article_no} ต้องคืนข้อมูลตัวบทกฎหมาย."""
    with TestClient(app) as client:
        resp = client.get("/v1/articles/40(1)")
        assert resp.status_code == 200
        data = resp.json()
        assert "article_no" in data
        assert "text" in data
