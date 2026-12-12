# Build from the repository root:  docker build -f api/Dockerfile -t clausedesk .
# One image holds the API and the built web app, so one container is the whole demo.

# 1. Build the web app.
FROM node:22-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web ./
RUN npm run build

# 2. The API, with the built web app next to it.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/
WORKDIR /app
COPY api/pyproject.toml api/uv.lock ./
RUN uv sync --frozen --no-dev
COPY api/app ./app
COPY --from=web /web/dist /app/web
ENV WEB_DIST=/app/web
RUN useradd --create-home clausedesk
USER clausedesk
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
