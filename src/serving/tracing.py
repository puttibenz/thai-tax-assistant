"""Execution Tracer for ThaiTax Assistant Observability & Diagnostics."""

import contextlib
import datetime
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from src.serving.schemas import (
    LatencyBreakdown,
    TokenUsage,
    ToolTrace,
    TraceInfo,
)

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()


class ExecutionTracer:
    """ตัวติดตามและบันทึกสถิติการประมวลผลคำขอ (Tracing & Metrics Collector)."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or str(uuid.uuid4())
        self.start_wall_time = datetime.datetime.now(datetime.UTC).isoformat()
        self.start_perf = time.perf_counter()

        self.latencies = {
            "guardrail_pre_ms": 0.0,
            "llm_ms": 0.0,
            "tool_ms": 0.0,
            "guardrail_post_ms": 0.0,
        }

        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tool_traces: list[ToolTrace] = []

    @contextlib.contextmanager
    def measure(self, phase: str):
        """Context Manager สำหรับวัดเวลาในแต่ละช่วงการประมวลผล (ms).

        Phases ที่รองรับ: 'guardrail_pre', 'llm', 'tool', 'guardrail_post'
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000.0
            key = f"{phase}_ms"
            if key in self.latencies:
                self.latencies[key] += round(elapsed, 2)
            else:
                self.latencies[key] = round(elapsed, 2)

    def record_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        latency_ms: float = 0.0,
        status: str = "success",
    ) -> None:
        """บันทึกการเรียกใช้ Tool ของ Agent."""
        safe_args = arguments or {}
        self.tool_traces.append(
            ToolTrace(
                tool_name=tool_name,
                arguments=safe_args,
                latency_ms=round(latency_ms, 2),
                status=status,
            )
        )

    def record_tokens(self, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        """บันทึกจำนวน Token ที่ใช้งาน."""
        self.prompt_tokens += max(0, prompt_tokens)
        self.completion_tokens += max(0, completion_tokens)

    def estimate_and_record_tokens(
        self, prompt_text: str, completion_text: str
    ) -> None:
        """ประมาณการจำนวน Token กรณีที่ Serving Backend ไม่ได้คืนตัวเลข token count.

        สูตรประมาณการ: ภาษาไทยเฉลี่ย 1 token ~ 3 ตัวอักษร, ภาษาอังกฤษ 1 token ~ 4 ตัวอักษร
        """
        p_tokens = max(1, len(prompt_text) // 3) if prompt_text else 0
        c_tokens = max(1, len(completion_text) // 3) if completion_text else 0
        self.record_tokens(p_tokens, c_tokens)

    def build_trace(self, total_ms: float | None = None) -> TraceInfo:
        """สร้าง TraceInfo object พร้อมสรุปสถิติทั้งหมด."""
        total = (
            total_ms
            if total_ms is not None
            else (time.perf_counter() - self.start_perf) * 1000.0
        )

        breakdown = LatencyBreakdown(
            guardrail_pre_ms=round(self.latencies.get("guardrail_pre_ms", 0.0), 2),
            llm_ms=round(self.latencies.get("llm_ms", 0.0), 2),
            tool_ms=round(self.latencies.get("tool_ms", 0.0), 2),
            guardrail_post_ms=round(self.latencies.get("guardrail_post_ms", 0.0), 2),
            total_ms=round(total, 2),
        )

        tokens = TokenUsage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.prompt_tokens + self.completion_tokens,
        )

        return TraceInfo(
            trace_id=self.trace_id,
            timestamp=self.start_wall_time,
            latency_breakdown=breakdown,
            token_usage=tokens,
            tool_traces=list(self.tool_traces),
        )

    def log_trace(
        self,
        trace_info: TraceInfo | None = None,
        filepath: str = "runs/traces.jsonl",
    ) -> None:
        """บันทึก Trace ในรูปแบบ Structured JSON Line ลงไฟล์สำหรับ Observability."""
        info = trace_info or self.build_trace()
        p = Path(filepath)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with _log_lock, open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(info.model_dump(), ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to write trace log to %s: %s", filepath, e)
