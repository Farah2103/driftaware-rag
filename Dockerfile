FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    DATA_DIR=/app/data \
    STORAGE_DIR=/app/storage \
    DATABASE_URL=sqlite:////app/storage/app.db \
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
# Install CPU PyTorch before the project requirements.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1" \
    && pip freeze | grep '^torch==' > /tmp/torch-constraints.txt \
    && pip install -c /tmp/torch-constraints.txt -r requirements.txt \
    && pip check

RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app
COPY --chown=app:app . /app
RUN sed -i 's/\r$//' /app/scripts/entrypoint.sh \
    && mkdir -p /app/storage && chown -R app:app /app/storage
USER app
EXPOSE 8000 5000
HEALTHCHECK --interval=30s --timeout=15s --start-period=90s --retries=3 \
    CMD ["python", "-m", "scripts.container_health"]
ENTRYPOINT ["sh", "/app/scripts/entrypoint.sh"]
