FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=UTC

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY manual_labels ./manual_labels
COPY sql ./sql

RUN pip install --no-cache-dir ".[visual,annotation,postgres]" \
    && mkdir -p /app/runtime

EXPOSE 9666

CMD ["btc-kline-regime", "--help"]
