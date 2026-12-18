# syntax=docker/dockerfile:1.7

# ---- Stage 1: Build dependencies & lightweight serving artifacts with uv ----
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.7.12 /uv /uvx /bin/

WORKDIR /app

# libgomp1 is required by LightGBM & XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY config/ ./config/
COPY sql/ ./sql/
COPY src/ ./src/
RUN uv sync --frozen --no-dev

# Generate lightweight deterministic serving artifacts & drift summary inside image
# so the container boots standalone with $0 external DB/storage cost on Azure Container Apps.
RUN .venv/bin/python -m demand_pricing.pipelines.run_all --no-mlflow \
    && rm -rf /app/data


# ---- Stage 2: Minimal production runtime ----
FROM python:3.12-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/config /app/config
COPY --from=builder /app/src /app/src
COPY --from=builder /app/artifacts /app/artifacts
COPY --from=builder /app/reports /app/reports

RUN chown -R appuser:appuser /app
USER appuser

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "demand_pricing.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
