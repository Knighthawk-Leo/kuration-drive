# Node agent: watches the queue and starts one worker container per job when capacity allows.
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/src:/workspace/kuration-sdk-private-release/src
RUN pip install "docker>=7" "sqlalchemy>=2.0" "psycopg[binary]>=3.1" "redis>=5" "numpy>=1.24" \
        "cryptography>=42"
WORKDIR /workspace
CMD ["python", "-m", "kplatform.agent"]
