# Rager — self-contained image for Railway (or any container host).
# Dependencies are frozen via uv.lock; the app listens on $PORT (Railway
# injects it; defaults to 8000 for local `docker run`).
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Install frozen deps first so code changes reuse the layer cache.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Package + UI assets. `docs/` and data CSVs are deliberately NOT copied:
# the document store lives in Postgres, not the image.
COPY app ./app
COPY templates ./templates
COPY static ./static

RUN uv sync --frozen --no-dev

EXPOSE 8000

# Railway sets PORT; fall back to 8000 for `docker run -p 8000:8000`.
CMD ["sh", "-c", "uv run --no-sync uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]