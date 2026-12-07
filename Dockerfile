FROM python:3.12-trixie
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
COPY api api
COPY models models
COPY src src
COPY pyproject.toml pyproject.toml
COPY DATA DATA
COPY uv.lock uv.lock
COPY README.md README.md

ENV UV_NO_DEV=1 \
    UV_FROZEN=1

RUN uv sync


CMD ["uv", "run", "--no-sync", "uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8080"]
