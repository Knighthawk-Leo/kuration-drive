# One image for both machines. Only dependencies are baked in; the repo is bind-mounted at
# /workspace at run time, so code changes never need a rebuild.
#   laptop (CPU):  docker compose build
#   A6000 server:  TORCH_INDEX=https://download.pytorch.org/whl/cu128 KDRIVE_TAG=cuda docker compose build
FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/mpl HOME=/tmp

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg make git curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch torchvision --index-url ${TORCH_INDEX}
RUN pip install "numpy>=1.24" "pyarrow>=23.0.1" "scikit-learn>=1.5" "matplotlib>=3.8" \
        "opencv-python-headless>=4.9" "av>=12" "jsonschema>=4.21" "fastapi>=0.110" \
        "uvicorn[standard]>=0.29" "pytest>=8" "hypothesis>=6.100" "huggingface_hub>=0.24" \
        tensorboard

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
