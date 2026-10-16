"""Ollama Serving Client using Async HTTPX."""

import logging
from typing import Any

import httpx

from src.serving.config import settings

logger = logging.getLogger(__name__)


class OllamaClient:
    """Async Client สำหรับเชื่อมต่อ Ollama Daemon."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout = timeout or settings.request_timeout_seconds

    async def generate(
        self,
        prompt: str,
        system: str | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """เรียกโมเดลผ่าน Ollama /api/generate endpoint.

        Args:
            prompt: ข้อความ prompt จากผู้ใช้หรือ agent
            system: system prompt
            temperature: sampling temperature

        Returns:
            dict ผลลัพธ์จาก Ollama API รวมทั้งข้อความ response และ latency stats
        """
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": 0.95,
                "stop": ["<|im_start|>", "<|im_end|>"],
            },
        }
        if system:
            payload["system"] = system

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            return response.json()

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> str:
        """ส่งบทสนทนาไปยัง Ollama /api/chat endpoint แบบ Async."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": 0.95,
            },
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"]

    def chat_sync(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
    ) -> str:
        """ส่งบทสนทนาไปยัง Ollama /api/chat endpoint แบบ Synchronous."""
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": 0.95,
            },
        }
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"]

    async def check_health(self) -> dict[str, Any]:
        """ตรวจสอบความพร้อมของ Ollama Daemon และค้นหารายชื่อโมเดล."""
        url = f"{self.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(url)
                if response.status_code == 200:
                    data = response.json()
                    models = [m.get("name") for m in data.get("models", [])]
                    is_model_loaded = any(self.model in m for m in models)
                    return {
                        "status": "ok",
                        "model_ready": is_model_loaded,
                        "available_models": models,
                    }
                return {"status": "error", "code": response.status_code}
        except httpx.ConnectError:
            return {"status": "down", "error": "Cannot connect to Ollama daemon"}
        except httpx.TimeoutException:
            return {"status": "timeout", "error": "Ollama health check timed out"}
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "error": str(e)}
