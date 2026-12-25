# Offline image: runs the checks and the replay demo. The study itself needs a local
# Ollama server and is not run inside this image.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY tests ./tests
COPY results ./results
RUN uv sync --frozen
CMD ["uv", "run", "--no-sync", "agentscale", "demo"]
