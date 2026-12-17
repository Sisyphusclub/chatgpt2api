ARG BUILDPLATFORM
ARG TARGETPLATFORM
ARG TARGETARCH

FROM node:22-alpine AS web-build

WORKDIR /app/web

COPY web/package.json web/bun.lock ./
RUN npm install

COPY VERSION /app/VERSION
COPY CHANGELOG.md /app/CHANGELOG.md
COPY web ./
RUN NEXT_PUBLIC_APP_VERSION="$(cat /app/VERSION)" npm run build


FROM python:3.13-slim AS app

ARG TARGETPLATFORM
ARG TARGETARCH

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    SENTINEL_CHROMIUM_PATH=/usr/bin/chromium

WORKDIR /app

# System dependencies:
# - chromium & fonts-liberation: Sentinel / browser verification fallback
# - git: Git storage backend
# - libpq-dev & gcc: PostgreSQL driver
# - openssl: TLS/crypto utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    chromium \
    fonts-liberation \
    git \
    libpq-dev \
    gcc \
    openssl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project \
    && uv pip install --python /app/.venv/bin/python 'uvloop==0.23.0' 'httptools==0.9.0'

COPY main.py ./
COPY config.json ./
COPY VERSION ./
COPY api ./api
COPY services ./services
COPY utils ./utils
COPY scripts ./scripts
COPY --from=web-build /app/web/out ./web_dist

EXPOSE 80

CMD ["/app/.venv/bin/uvicorn", "main:app", "--host", "0.0.0.0", "--port", "80", "--loop", "uvloop", "--http", "httptools", "--access-log"]
