"""Pydantic Schemas for ThaiTax Assistant API Service."""

from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """คำขอสอบถามข้อมูลภาษี."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="ข้อความคำถามเกี่ยวกับภาษีเงินได้บุคคลธรรมดา",
        examples=["เงินเดือน 50,000 บาทต่อเดือน หักลดหย่อนส่วนตัวได้เท่าไหร่?"],
    )
    tax_year: int = Field(
        default=2568,
        ge=2560,
        le=2575,
        description="ปีภาษีที่ต้องการสอบถาม (ค่าเริ่มต้น 2568)",
        examples=[2568],
    )
    session_id: str | None = Field(
        default=None,
        description="รหัสระบุเซสชันสำหรับติดตามการสนทนา (ถ้ามี)",
        examples=["sess-123e4567-e89b-12d3-a456-426614174000"],
    )


class LatencyBreakdown(BaseModel):
    """รายละเอียดสถิติเวลาที่ใช้ในแต่ละขั้นตอน (หน่วย: มิลลิวินาที)."""

    guardrail_pre_ms: float = Field(
        default=0.0, ge=0.0, description="เวลา Pre-check Guardrail (ms)"
    )
    llm_ms: float = Field(default=0.0, ge=0.0, description="เวลาเรียกโมเดล LLM รวม (ms)")
    tool_ms: float = Field(default=0.0, ge=0.0, description="เวลารัน Tools รวม (ms)")
    guardrail_post_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="เวลา Post-check Guardrail & Citation (ms)",
    )
    total_ms: float = Field(default=0.0, ge=0.0, description="เวลารวมทั้งหมด (ms)")


class TokenUsage(BaseModel):
    """สถิติการใช้งาน Token ในการประมวลผลคำขอ."""

    prompt_tokens: int = Field(default=0, ge=0, description="จำนวน Input/Prompt tokens")
    completion_tokens: int = Field(
        default=0, ge=0, description="จำนวน Output/Completion tokens"
    )
    total_tokens: int = Field(default=0, ge=0, description="จำนวน tokens รวม")


class ToolTrace(BaseModel):
    """บันทึกข้อมูล Trace รายการเครื่องมือที่ Agent เรียกใช้."""

    tool_name: str = Field(..., description="ชื่อเครื่องมือที่เรียกใช้")
    arguments: dict[str, Any] = Field(
        default_factory=dict, description="พารามิเตอร์ที่ส่งให้เครื่องมือ"
    )
    latency_ms: float = Field(
        default=0.0, ge=0.0, description="เวลาที่เครื่องมือใช้ในการทำงาน (ms)"
    )
    status: str = Field(
        default="success",
        description="สถานะการทำงาน ('success' หรือ 'error')",
    )


class TraceInfo(BaseModel):
    """ข้อมูล Tracing รวมของคำขอ (Observability & Diagnostics)."""

    trace_id: str = Field(..., description="รหัสเฉพาะประจำ Trace (UUID)")
    timestamp: str = Field(..., description="เวลาที่เริ่มประมวลผล (ISO 8601)")
    latency_breakdown: LatencyBreakdown = Field(
        default_factory=LatencyBreakdown,
        description="สถิติเวลาในแต่ละขั้นตอน",
    )
    token_usage: TokenUsage = Field(
        default_factory=TokenUsage,
        description="การใช้ Token ในการประมวลผล",
    )
    tool_traces: list[ToolTrace] = Field(
        default_factory=list,
        description="รายการ Trace ของ Tools ที่ถูกเรียก",
    )


class QueryResponse(BaseModel):
    """ผลการตอบคำถามภาษีพร้อมการอ้างอิงและ Disclaimer."""

    query: str = Field(..., description="คำถามที่ส่งเข้ามา")
    tax_year: int = Field(..., description="ปีภาษีที่ประมวลผล")
    answer: str = Field(
        ..., description="คำตอบที่ผ่าน Guardrail และแนบ Disclaimer เรียบร้อย"
    )
    citations: list[str] = Field(
        default_factory=list,
        description="รายการมาตรากฎหมายที่ตรวจพบและได้รับการสนับสนุนจาก Chunks",
    )
    is_refusal: bool = Field(
        ...,
        description="ระบุว่าคำตอบเป็นคำปฏิเสธ (Out-of-Scope / ไม่พบหลักฐาน) หรือไม่",
    )
    guardrail_action: str = Field(
        ...,
        description="การดำเนินการของ Guardrails ('allow', 'refusal', 'modified')",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="เวลาที่ใช้ในการประมวลผลคำขอทั้งหมด (มิลลิวินาที)",
    )
    session_id: str | None = Field(
        default=None,
        description="รหัสประจำเซสชัน",
    )
    trace: TraceInfo | None = Field(
        default=None,
        description="ข้อมูล Tracing อย่างละเอียด (Latency breakdown, Tokens, Tool traces)",
    )


class HealthCheckResponse(BaseModel):
    """ผลการตรวจสอบสถานะระบบ (Liveness & Readiness)."""

    status: str = Field(..., description="สถานะภาพรวม ('healthy' หรือ 'unhealthy')")
    version: str = Field(default="1.0.0", description="เวอร์ชันของระบบ")
    timestamp: str = Field(..., description="เวลาที่ตรวจสอบ (ISO 8601)")
    checks: dict[str, Any] | None = Field(
        default=None,
        description="รายละเอียดการเชื่อมต่อไปยังบริการภายนอก เช่น Ollama, Qdrant",
    )


class ErrorDetail(BaseModel):
    """รายละเอียดข้อผิดพลาดของ API."""

    code: int = Field(..., description="HTTP Status Code")
    error: str = Field(..., description="ประเภทหรือหัวข้อข้อผิดพลาด")
    message: str = Field(..., description="คำอธิบายข้อผิดพลาด")
