"""Tests for Streamlit UI helper functions."""

from unittest.mock import MagicMock, patch

from src.ui.app import (
    QUICK_PROMPTS,
    check_api_health,
    fetch_article_text,
    query_tax_assistant,
)


def test_quick_prompts_structure():
    """QUICK_PROMPTS ต้องมีข้อมูลครบทั้ง category, label, และ query."""
    assert len(QUICK_PROMPTS) >= 4
    for p in QUICK_PROMPTS:
        assert "category" in p
        assert "label" in p
        assert "query" in p
        assert len(p["query"]) > 5


def test_check_api_health_success():
    """check_api_health คืน connected=True เมื่อ API ตอบ 200."""
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_resp_health = MagicMock(status_code=200)
        mock_resp_health.json.return_value = {"status": "healthy"}
        mock_resp_ready = MagicMock(status_code=200)

        mock_client.get.side_effect = [mock_resp_health, mock_resp_ready]
        mock_client.__enter__.return_value = mock_client
        mock_client_cls.return_value = mock_client

        res = check_api_health("http://localhost:8000")
        assert res["connected"] is True
        assert res["ready"] is True


def test_check_api_health_failure():
    """check_api_health คืน connected=False เมื่อไม่สามารถเชื่อมต่อได้."""
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.get.side_effect = Exception("Connection refused")
        mock_client.__enter__.return_value = mock_client
        mock_client_cls.return_value = mock_client

        res = check_api_health("http://localhost:8000")
        assert res["connected"] is False
        assert res["ready"] is False


def test_fetch_article_text():
    """fetch_article_text ดึงข้อมูลตัวบทกฎหมายสำเร็จ."""
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "article_no": "40(1)",
            "text": "เงินได้เนื่องจากการจ้างแรงงาน",
            "source": "ประมวลรัษฎากร",
        }
        mock_client.get.return_value = mock_resp
        mock_client.__enter__.return_value = mock_client
        mock_client_cls.return_value = mock_client

        data = fetch_article_text("http://localhost:8000", "40(1)")
        assert data["article_no"] == "40(1)"
        assert "เงินได้" in data["text"]


def test_query_tax_assistant():
    """query_tax_assistant ส่งคำถามและรับคำตอบพร้อม citations และ trace."""
    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "query": "เงินเดือน 50,000 บาท",
            "answer": "หักลดหย่อนได้ 60,000 บาท",
            "citations": ["40(1)", "47(1)(ก)"],
            "trace": {"latency_breakdown": {"total_ms": 120.0}},
        }
        mock_client.post.return_value = mock_resp
        mock_client.__enter__.return_value = mock_client
        mock_client_cls.return_value = mock_client

        res = query_tax_assistant("http://localhost:8000", "เงินเดือน 50,000 บาท")
        assert res["answer"] == "หักลดหย่อนได้ 60,000 บาท"
        assert len(res["citations"]) == 2
