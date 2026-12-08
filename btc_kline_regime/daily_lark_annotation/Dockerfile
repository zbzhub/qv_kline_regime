FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Shanghai

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY daily_labeler ./daily_labeler

RUN mkdir -p /app/config /app/runtime

CMD ["python", "-m", "daily_labeler", "--help"]
