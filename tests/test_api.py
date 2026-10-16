"""Unit and Integration Tests for ThaiTax Assistant FastAPI Service."""

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# ตรวจสอบว่ามี fastapi ก่อน import (เพื่อให้แสดงข้อความเตือนชัดเจนถ้ายังไม่ได้ลง)
fastapi = pytest.importorskip("fastapi", reason="fastapi not installed yet")
from fastapi.testclient import TestClient  # noqa: E402
import httpx  # noqa: E402

from src.agent.guardrails import LEGAL_DISCLAIMER  # noqa: E402
from src.agent.loop import AgentLoop  # noqa: E402
from src.serving.app import app, get_agent_loop, get_ollama_client  # noqa: E402
from src.serving.client import OllamaClient  # noqa: E402


@pytest.fixture
def client():
    """Fixture สำหรับ TestClient."""
    with TestClient(app) as test_client:
        yield test_client


# =====================================================================
# Tests: Root & Health Check Endpoints
# =====================================================================


def test_root_endpoint(client):
    """GET / ต้องคืนข้อมูล metadata ของ service และลิงก์เอกสาร."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "service" in data
    assert data["docs_url"] == "/docs"
    assert data["health_url"] == "/health"


def test_health_liveness(client):
    """GET /health ต้องคืนสถานะ healthy เสมอ (Liveness probe สำหรับ Docker)."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "timestamp" in data
    assert data["checks"]["app"] == "ok"


def test_health_readiness_healthy(client):
    """GET /health/ready คืน 200 เมื่อ Ollama และ Retriever พร้อมใช้งาน."""
    mock_ollama = MagicMock(spec=OllamaClient)
    mock_ollama.check_health = AsyncMock(
        return_value={
            "status": "ok",
            "model_ready": True,
            "available_models": ["thaitax-agent:3b-q4_K_M"],
        }
    )

    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama
    try:
        response = client.get("/health/ready")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["checks"]["ollama"]["status"] == "ok"
    finally:
        app.dependency_overrides.clear()


def test_health_readiness_unhealthy(client):
    """GET /health/ready คืน 503 เมื่อ Ollama ไม่พร้อมใช้งาน."""
    mock_ollama = MagicMock(spec=OllamaClient)
    mock_ollama.check_health = AsyncMock(
        return_value={"status": "down", "error": "Cannot connect to Ollama daemon"}
    )

    app.dependency_overrides[get_ollama_client] = lambda: mock_ollama
    try:
        response = client.get("/health/ready")
        assert response.status_code == 503
        data = response.json()
        assert "detail" in data
        assert data["detail"]["status"] == "unhealthy"
    finally:
        app.dependency_overrides.clear()


# =====================================================================
# Tests: /v1/query & /v1/chat Endpoints
# =====================================================================


def test_query_out_of_scope_precheck(client):
    """คำถามนอกขอบเขต เช่น ภาษีนิติบุคคล ต้องถูกสกัดกั้นตั้งแต่ Pre-check ทันที."""
    payload = {
        "query": "อัตราภาษีเงินได้นิติบุคคลของบริษัทจำกัดปี 2568 คิดกี่เปอร์เซ็นต์?",
        "tax_year": 2568,
    }
    response = client.post("/v1/query", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["is_refusal"] is True
    assert data["guardrail_action"] == "refusal"
    assert "เฉพาะข้อมูลภาษีเงินได้บุคคลธรรมดา" in data["answer"]


def test_query_normal_grounded_answer(client):
    """คำถามปกติที่ตอบได้และมี Citation ต้องคืน 200 พร้อมผลลัพธ์และ Disclaimer."""
    mock_loop = MagicMock(spec=AgentLoop)
    mock_loop.run.return_value = {
        "answer": f"เงินเดือนเป็นเงินได้ตามมาตรา 40(1) หักลดหย่อนส่วนตัวได้ตามมาตรา 47(1)(ก){LEGAL_DISCLAIMER}",
        "finish_reason": "stop",
        "guardrail": {
            "passed": True,
            "action": "allow",
            "citations": ["40(1)", "47(1)(ก)"],
        },
        "session_chunks": [],
    }

    app.dependency_overrides[get_agent_loop] = lambda: mock_loop
    try:
        payload = {
            "query": "เงินเดือน 50,000 บาท หักลดหย่อนส่วนตัวได้เท่าไร?",
            "tax_year": 2568,
            "session_id": "test-sess-001",
        }
        response = client.post("/v1/query", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["is_refusal"] is False
        assert data["guardrail_action"] == "allow"
        assert "40(1)" in data["citations"]
        assert "47(1)(ก)" in data["citations"]
        assert data["session_id"] == "test-sess-001"
        assert data["latency_ms"] >= 0.0
    finally:
        app.dependency_overrides.clear()


def test_chat_alias_endpoint(client):
    """Endpoint /v1/chat ต้องทำงานได้เหมือน /v1/query."""
    mock_loop = MagicMock(spec=AgentLoop)
    mock_loop.run.return_value = {
        "answer": f"เงินเดือนเป็นเงินได้ตามมาตรา 40(1){LEGAL_DISCLAIMER}",
        "finish_reason": "stop",
        "guardrail": {
            "passed": True,
            "action": "allow",
            "citations": ["40(1)"],
        },
        "session_chunks": [],
    }

    app.dependency_overrides[get_agent_loop] = lambda: mock_loop
    try:
        payload = {"query": "เงินเดือนคือเงินได้ประเภทไหน?"}
        response = client.post("/v1/chat", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["is_refusal"] is False
        assert "40(1)" in data["citations"]
    finally:
        app.dependency_overrides.clear()


def test_query_validation_error(client):
    """เมื่อส่ง Request ผิด Schema (เช่น query ว่างเปล่า) ต้องคืน HTTP 422."""
    payload = {"query": "", "tax_year": 2568}
    response = client.post("/v1/query", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert data["code"] == 422
    assert data["error"] == "Validation Error"


def test_query_timeout_handling(client):
    """เมื่อ AgentLoop หรือ Serving Backend Timeout ต้องคืน HTTP 504."""
    mock_loop = MagicMock(spec=AgentLoop)
    mock_loop.run.side_effect = httpx.TimeoutException("Serving request timed out")

    app.dependency_overrides[get_agent_loop] = lambda: mock_loop
    try:
        payload = {"query": "คำถามที่ทำให้โมเดลคิดนานจน Timeout"}
        response = client.post("/v1/query", json=payload)
        assert response.status_code == 504
        data = response.json()
        assert data["code"] == 504
        assert data["error"] == "Gateway Timeout"
    finally:
        app.dependency_overrides.clear()


def test_query_connection_error_handling(client):
    """เมื่อเชื่อมต่อไปยัง Ollama ไม่ได้ ต้องคืน HTTP 503."""
    mock_loop = MagicMock(spec=AgentLoop)
    mock_loop.run.side_effect = httpx.ConnectError("Failed to connect to Ollama")

    app.dependency_overrides[get_agent_loop] = lambda: mock_loop
    try:
        payload = {"query": "เงินเดือน 30,000 บาท เสียภาษีเท่าไร?"}
        response = client.post("/v1/query", json=payload)
        assert response.status_code == 503
        data = response.json()
        assert data["code"] == 503
        assert data["error"] == "Service Unavailable"
    finally:
        app.dependency_overrides.clear()
