# API service: auth, REST, WebSocket, recipe previews. No torch / ffmpeg (jobs run in workers).
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace/src:/workspace/kuration-sdk-private-release/src HOME=/tmp
RUN pip install "numpy>=1.24" "pyarrow>=23.0.1" "fastapi>=0.110" "uvicorn[standard]>=0.29" \
        "sqlalchemy>=2.0" "psycopg[binary]>=3.1" "redis>=5" "argon2-cffi>=23" "pyjwt>=2.8" \
        "cryptography>=42" "python-multipart>=0.0.9" "opencv-python-headless>=4.9"
WORKDIR /workspace
CMD ["uvicorn", "kplatform.api:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "src"]
