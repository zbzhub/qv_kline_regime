FROM python:3.12-slim

ARG HTTP_PROXY
ARG HTTPS_PROXY

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir "polars>=1.30,<2" "psycopg[binary]>=3.2,<4"

COPY sync_regime.py /app/sync_regime.py
COPY backfill_btc_daily.py /app/backfill_btc_daily.py

USER 65532:65532

ENTRYPOINT ["python", "/app/sync_regime.py"]
