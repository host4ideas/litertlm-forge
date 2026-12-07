# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

LABEL org.opencontainers.image.title="litertlm-forge"
LABEL org.opencontainers.image.description="Convert Hugging Face / PyTorch models to LiteRT-LM .litertlm bundles"
LABEL org.opencontainers.image.licenses="AGPL-3.0-only"
LABEL org.opencontainers.image.source="https://github.com/host4ideas/litertlm-forge"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m pip install --upgrade pip \
    && python -m pip install .

# The heavy conversion/runtime stack. Use build args to pin versions for a
# reproducible image, for example:
#   docker build \
#     --build-arg LITERT_TORCH_VERSION=0.9.4 \
#     --build-arg LITERT_LM_BUILDER_VERSION=0.20.1 \
#     --build-arg LITERT_LM_VERSION=0.20.1 \
#     -t litertlm-forge .
ARG LITERT_TORCH_VERSION=latest
ARG LITERT_LM_BUILDER_VERSION=latest
ARG LITERT_LM_VERSION=latest

RUN set -eux; \
    if [ "$LITERT_TORCH_VERSION" = "latest" ]; then \
        python -m pip install litert-torch; \
    else \
        python -m pip install "litert-torch==${LITERT_TORCH_VERSION}"; \
    fi; \
    if [ "$LITERT_LM_BUILDER_VERSION" = "latest" ]; then \
        python -m pip install litert-lm-builder; \
    else \
        python -m pip install "litert-lm-builder==${LITERT_LM_BUILDER_VERSION}"; \
    fi; \
    if [ "$LITERT_LM_VERSION" = "latest" ]; then \
        python -m pip install litert-lm; \
    else \
        python -m pip install "litert-lm==${LITERT_LM_VERSION}"; \
    fi

WORKDIR /work

# Mount host folders here:
#   -v "$PWD/models:/models" -v "$PWD/out:/out"
VOLUME ["/models", "/out"]

ENTRYPOINT ["litertlm-forge"]
CMD ["--help"]
