# two images: `app` runs the python services (setup, backend, agents), `web` serves the built screens

FROM python:3.12.16-slim-trixie AS app
COPY --from=ghcr.io/astral-sh/uv:0.12.19 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
# the packages first, so a change to the code does not install them again
COPY pyproject.toml uv.lock .python-version ./
COPY backend/pyproject.toml backend/
COPY datagen/pyproject.toml datagen/
COPY agents/pyproject.toml agents/
COPY evals/pyproject.toml evals/
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-workspace
COPY backend/src backend/src
COPY datagen/src datagen/src
COPY agents/src agents/src
COPY evals/src evals/src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev
# the cache folder is made here so that the volume mounted on it belongs to this user
RUN useradd --create-home app && mkdir -p /home/app/.cache/huggingface && chown -R app:app /home/app/.cache
USER app
ENV PATH=/app/.venv/bin:$PATH

FROM node:24.16.0-slim AS web-build
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY web/ ./
RUN npm run build

FROM nginx:1.30.9-alpine AS web
COPY web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=web-build /web/dist /usr/share/nginx/html
