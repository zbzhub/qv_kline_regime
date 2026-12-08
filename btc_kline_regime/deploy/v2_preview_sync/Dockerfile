FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts

RUN pip install --no-cache-dir ".[postgres]" \
    && mkdir -p /app/runtime/data /app/runtime/outputs /app/config

CMD ["python", "/app/scripts/run_v2_preview_sync.py", "--help"]
