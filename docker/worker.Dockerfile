# Task executor image: everything a job needs (Kuration SDK, OpenCV, ffmpeg, torch).
# One container per job, started by the node agent; also the `dev` CLI container.
# Only dependencies are baked in; the repo is bind-mounted at /workspace at run time.
#   laptop (CPU):  docker compose build worker
#   A6000 (CUDA):  docker compose -f docker-compose.gpu.yml build
FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/mpl HOME=/tmp USER=kdrive TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg make git curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch torchvision --index-url ${TORCH_INDEX}
RUN pip install "numpy>=1.24" "pyarrow>=23.0.1" "scikit-learn>=1.5" "matplotlib>=3.8" \
        "opencv-python-headless>=4.9" "av>=12" "jsonschema>=4.21" "fastapi>=0.110" \
        "uvicorn[standard]>=0.29" "pytest>=8" "hypothesis>=6.100" "huggingface_hub>=0.24" safetensors \
        tensorboard "sqlalchemy>=2.0" "psycopg[binary]>=3.1" "redis>=5" "cryptography>=42"

RUN pip install "argon2-cffi>=23" "pyjwt>=2.8"

# Editable installs in "compat" mode only drop a .pth pointing at /workspace/... plus the
# entry-point metadata. The real sources come from the bind mount at run time.
WORKDIR /workspace
COPY kuration-sdk-private-release/pyproject.toml kuration-sdk-private-release/README.md kuration-sdk-private-release/
COPY kuration-sdk-private-release/src kuration-sdk-private-release/src
COPY pyproject.toml README.md ./
COPY src/kdrive/__init__.py src/kdrive/__init__.py
RUN pip install --no-deps --config-settings editable_mode=compat -e ./kuration-sdk-private-release \
 && pip install --no-deps --config-settings editable_mode=compat -e . \
 && chmod -R a+rwX /usr/local/lib/python3.11/site-packages/*.pth

CMD ["bash"]
