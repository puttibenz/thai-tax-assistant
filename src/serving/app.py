"""FastAPI Application for ThaiTax Assistant Service."""

import datetime
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.agent.loop import AgentLoop
from src.agent.tools import TaxTools
from src.chunking.schema import Chunk
from src.retrieval.bm25 import BM25Retriever
from src.serving.client import OllamaClient
from src.serving.config import settings
from src.serving.schemas import (
    ErrorDetail,
    HealthCheckResponse,
    QueryRequest,
    QueryResponse,
)
from src.serving.tracing import ExecutionTracer

logger = logging.getLogger(__name__)

# Global instances for caching across requests
_cached_tools: TaxTools | None = None
_cached_retriever: BM25Retriever | None = None
_cached_agent_loop: AgentLoop | None = None


def get_ollama_client() -> OllamaClient:
    """Dependency: คืนค่า OllamaClient."""
    return OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.request_timeout_seconds,
    )


def initialize_agent_loop(
    chunks_path: str = "data/processed/chunks.jsonl",
    client: OllamaClient | None = None,
) -> AgentLoop:
    """สร้างหรือคืนค่า AgentLoop ที่ผูกกับ Ollama และ TaxTools."""
    global _cached_tools, _cached_retriever, _cached_agent_loop

    if _cached_agent_loop is not None:
        return _cached_agent_loop

    ollama_cli = client or get_ollama_client()

    # โหลด Chunks และทำ Indexing สำหรับ BM25 Retriever
    p = Path(chunks_path)
    chunks: list[Chunk] = []
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                line_str = line.strip()
                if line_str:
                    try:
                        chunks.append(Chunk.model_validate_json(line_str))
                    except Exception as e:  # noqa: BLE001
                        logger.warning("Failed to parse chunk line: %s", e)

    retriever = BM25Retriever()
    if chunks:
        retriever.index_chunks(chunks)

    _cached_retriever = retriever
    _cached_tools = TaxTools(retriever=retriever)

    # ฟังก์ชันเรียกโมเดลผ่าน Ollama Client
    def model_callable(messages: list[dict[str, str]]) -> str:
        return ollama_cli.chat_sync(messages)

    _cached_agent_loop = AgentLoop(
        model_callable=model_callable,
        tools=_cached_tools.get_tools_map(),
        enable_guardrails=True,
    )
    return _cached_agent_loop


def get_agent_loop() -> AgentLoop:
    """FastAPI Dependency สำหรับดึง AgentLoop (สามารถ override ใน tests ได้ง่าย)."""
    return initialize_agent_loop()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle event handler สำหรับเริ่มและปิดระบบ."""
    logger.info("Initializing ThaiTax Assistant service...")
    try:
        initialize_agent_loop()
        logger.info("Knowledge base and Agent loop successfully initialized.")
    except Exception as e:  # noqa: BLE001
        logger.error("Error during startup initialization: %s", e)
    yield
    logger.info("Shutting down ThaiTax Assistant service.")


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description="Production REST API for ThaiTax Assistant (Personal Income Tax Knowledge Agent).",
    lifespan=lifespan,
)


# =====================================================================
# Error Handlers
# =====================================================================


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """จัดการข้อผิดพลาดเมื่อข้อมูล Request ไม่ตรงตาม Pydantic Schema (HTTP 422)."""
    errors = exc.errors()
    detail_msg = errors[0].get("msg") if errors else "Invalid request body"
    loc = errors[0].get("loc") if errors else []
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorDetail(
            code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error="Validation Error",
            message=f"{detail_msg} at {loc}",
        ).model_dump(),
    )


@app.exception_handler(httpx.TimeoutException)
async def timeout_exception_handler(request: Request, exc: httpx.TimeoutException):
    """จัดการกรณีเรียก Serving LLM เกินเวลาที่กำหนด (HTTP 504)."""
    logger.error("Request to serving backend timed out: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content=ErrorDetail(
            code=status.HTTP_504_GATEWAY_TIMEOUT,
            error="Gateway Timeout",
            message="การประมวลผลคำตอบจากโมเดลใช้เวลานานเกินกำหนด (Timeout)",
        ).model_dump(),
    )


@app.exception_handler(httpx.ConnectError)
async def connection_exception_handler(request: Request, exc: httpx.ConnectError):
    """จัดการกรณีเชื่อมต่อ Serving Daemon ไม่ได้ (HTTP 503)."""
    logger.error("Cannot connect to Ollama daemon: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=ErrorDetail(
            code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error="Service Unavailable",
            message="ไม่สามารถเชื่อมต่อไปยังโมเดล Serving Engine (Ollama) ได้ในขณะนี้",
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """จัดการกรณีเกิด Exception ที่ไม่ได้คาดการณ์ไว้ (HTTP 500)."""
    logger.exception("Unhandled server exception: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorDetail(
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error="Internal Server Error",
            message=str(exc)
            if settings.debug
            else "เกิดข้อผิดพลาดภายในระบบ กรุณาลองใหม่อีกครั้ง",
        ).model_dump(),
    )


# =====================================================================
# Endpoints
# =====================================================================


@app.get("/", tags=["Info"])
async def root() -> dict[str, str]:
    """ข้อมูลเบื้องต้นของบริการ."""
    return {
        "service": settings.app_name,
        "version": settings.version,
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get(
    "/health",
    response_model=HealthCheckResponse,
    tags=["Monitoring"],
    summary="Liveness Probe",
)
async def health_check() -> HealthCheckResponse:
    """Liveness Probe: ตอบกลับอย่างรวดเร็ว (HTTP 200) เพื่อยืนยันว่า Process ยังทำงานอยู่."""
    return HealthCheckResponse(
        status="healthy",
        version=settings.version,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        checks={"app": "ok"},
    )


@app.get(
    "/health/ready",
    response_model=HealthCheckResponse,
    tags=["Monitoring"],
    summary="Readiness Probe",
)
async def readiness_check(
    client: OllamaClient = Depends(get_ollama_client),  # noqa: B008
) -> HealthCheckResponse:
    """Readiness Probe: ตรวจสอบความพร้อมของ Ollama Daemon และ Retriever."""
    ollama_health = await client.check_health()
    retriever_ready = _cached_retriever is not None

    all_ready = ollama_health.get("status") == "ok" and retriever_ready
    overall_status = "healthy" if all_ready else "unhealthy"

    resp = HealthCheckResponse(
        status=overall_status,
        version=settings.version,
        timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        checks={
            "ollama": ollama_health,
            "retriever": "ready" if retriever_ready else "not_initialized",
        },
    )

    if not all_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=resp.model_dump(),
        )

    return resp


@app.get(
    "/v1/articles/{article_no:path}",
    tags=["Knowledge Base"],
    summary="ดึงตัวบทมาตราฉบับเต็มตามเลขมาตรา",
)
async def get_article_by_number(article_no: str) -> dict[str, Any]:
    """ดึงตัวบทมาตราฉบับเต็มเพื่อใช้ใน Citation Inspector."""
    global _cached_tools
    if _cached_tools is None:
        initialize_agent_loop()
    if _cached_tools is not None:
        article = _cached_tools.get_article(article_no)
        if "text" in article:
            return article
    return {
        "article_no": article_no,
        "text": f"ไม่พบข้อมูลตัวบทมาตรา {article_no} ในคลังข้อมูล [ยังไม่ยืนยัน ตรวจตัวบทจริงเสมอ]",
        "source": "ไม่ระบุ",
    }


@app.post(
    "/v1/query",
    response_model=QueryResponse,
    tags=["Agent Query"],
    summary="สอบถามข้อมูลภาษีเงินได้บุคคลธรรมดา",
)
@app.post(
    "/v1/chat",
    response_model=QueryResponse,
    tags=["Agent Query"],
    summary="Alias สำหรับสอบถามข้อมูลภาษี (เหมือน /v1/query)",
)
async def handle_query(
    payload: QueryRequest,
    agent_loop: AgentLoop = Depends(get_agent_loop),  # noqa: B008
) -> QueryResponse:
    """ประมวลผลคำถามผู้ใช้ผ่าน Pre-check Guardrail -> Agent Loop -> Post-check Guardrail พร้อม Tracing.

    - **query**: ข้อความคำถามเกี่ยวกับภาษีเงินได้บุคคลธรรมดา
    - **tax_year**: ปีภาษี (ค่าเริ่มต้น 2568)
    - **session_id**: รหัสเซสชัน (ถ้ามี)
    """
    start_time = time.perf_counter()
    tracer = ExecutionTracer()

    try:
        # รัน Agent Loop ใน worker thread เพื่อไม่ให้บล็อก asyncio event loop
        result = await anyio.to_thread.run_sync(agent_loop.run, payload.query, tracer)
    except httpx.TimeoutException:
        raise
    except httpx.ConnectError:
        raise
    except Exception as e:
        logger.error("AgentLoop execution error: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Agent execution failed: {e}",
        ) from e

    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # รวบรวมข้อมูล Trace และบันทึกลง runs/traces.jsonl
    trace_info = result.get("trace") or tracer.build_trace(total_ms=elapsed_ms)
    trace_info.latency_breakdown.total_ms = elapsed_ms
    tracer.log_trace(trace_info)

    guardrail_info = result.get("guardrail", {})
    action = guardrail_info.get("action", "allow")
    is_refusal = (
        action == "refusal"
        or result.get("finish_reason") == "guardrail_refusal"
        or "ขออภัย" in result.get("answer", "")
    )

    citations = guardrail_info.get("citations") or []

    return QueryResponse(
        query=payload.query,
        tax_year=payload.tax_year,
        answer=result.get("answer", ""),
        citations=citations,
        is_refusal=is_refusal,
        guardrail_action=action,
        latency_ms=elapsed_ms,
        session_id=payload.session_id,
        trace=trace_info,
    )
