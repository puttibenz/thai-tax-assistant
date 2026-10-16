# syntax=docker/dockerfile:1

# =====================================================================
# Stage 1: Builder
# =====================================================================
FROM python:3.11-slim AS builder

# ตั้งค่า Environment สำหรับ Python และ uv
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# ติดตั้ง uv จาก official image
COPY --from=ghcr.io/astral-sh/uv:0.5.24 /uv /uvx /bin/

WORKDIR /app

# คัดลอก pyproject.toml และ uv.lock สำหรับติดตั้ง Dependencies ชั้นแรก (Layer caching)
COPY pyproject.toml uv.lock ./

# ติดตั้ง Dependencies โดยคอนฟิก PyTorch เป็น CPU-only เพื่อลดขนาด Image จาก 8 GB เหลือ < 1.5 GB
# (ใน Container API ทำหน้าที่เป็น Web Controller และเชื่อมต่อไปยัง Serving Engine ภายนอก)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
    --extra-index-url https://download.pytorch.org/whl/cpu

# คัดลอกซอร์สโค้ดของแอปพลิเคชัน
COPY src/ ./src/
COPY README.md ./

# ทำการ Sync แพ็กเกจของโปรเจกต์
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
    --extra-index-url https://download.pytorch.org/whl/cpu

# =====================================================================
# Stage 2: Runner
# =====================================================================
FROM python:3.11-slim AS runner

# ตั้งค่า Environment
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    ENVIRONMENT="production" \
    PORT=8000

WORKDIR /app

# สร้าง Non-root user เพื่อความปลอดภัย
RUN groupadd -g 1001 thaitax && \
    useradd -u 1001 -g thaitax -m -s /bin/bash thaitax

# คัดลอก Virtual Environment และซอร์สโค้ดจาก Builder
COPY --from=builder --chown=thaitax:thaitax /app/.venv /app/.venv
COPY --chown=thaitax:thaitax src/ /app/src/

# คัดลอก Chunks ข้อมูลตั้งต้นสำหรับ Self-contained execution
RUN mkdir -p /app/data/processed && chown -R thaitax:thaitax /app/data
COPY --chown=thaitax:thaitax data/processed/chunks.jsonl /app/data/processed/chunks.jsonl

# สลับเป็น non-root user
USER thaitax

# พอร์ตสำหรับ FastAPI Service
EXPOSE 8000

# ตรวจสอบสถานะการทำงานของ Container ด้วย Python standard library (ไม่ต้องลง curl)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').getcode() == 200 else 1)"

# คำสั่งรัน FastAPI ด้วย Uvicorn
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
