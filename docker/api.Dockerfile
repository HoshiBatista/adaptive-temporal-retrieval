# syntax=docker/dockerfile:1.7
# API image: the locked Python environment plus the package; no data, models or weights.
# Benchmark data, base models and checkpoints are mounted read-only at runtime (compose.yaml)
# because the TimelyRAG redistribution terms are unresolved (docs/dataset_card.md).

FROM ghcr.io/astral-sh/uv:0.12.0 AS uv

FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
# Dependencies first so source edits do not invalidate the heavy layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
      --extra service --extra dense --extra korean
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable \
      --extra service --extra dense --extra korean

FROM python:3.12-slim AS runtime
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
# Committed aggregates only (no benchmark text) for the /api/research page.
COPY experiments/results ./experiments/results
RUN mkdir -p artifacts/service_cache artifacts/kb && chown -R app:app artifacts
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    TP_DEVICE=cpu
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=2)"]
CMD ["temporalproof-serve"]
