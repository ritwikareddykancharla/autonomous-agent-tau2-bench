FROM python:3.12-slim

WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY bench ./bench
COPY ui ./ui

RUN uv sync --no-dev

EXPOSE 8000
CMD ["uv", "run", "uvicorn", "tau2_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
