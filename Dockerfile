FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Layer 1: dependencies only (rebuilt only when pyproject.toml or uv.lock change)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

# Layer 2: our code (rebuilt when code changes, fast)
COPY src ./src
COPY configs ./configs
COPY README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Don't run as root inside the container
RUN useradd --create-home robolearn && mkdir -p /app/logs && chown robolearn /app/logs
USER robolearn

EXPOSE 8000
ENTRYPOINT ["robolearn"]
CMD ["serve", "--config", "configs/runtime/docker.yaml"]