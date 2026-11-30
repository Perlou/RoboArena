# ---- 阶段 1：构建 React + Vite 前端静态产物 ----
FROM node:20-slim AS web-builder
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- 阶段 2：Python 3.12 运行时镜像（不含 Node，只跑服务与 CPU 推理，架构第 10 节） ----
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    MUJOCO_GL=osmesa \
    ROBOARENA_WEB_DIR=/app/web/dist

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libosmesa6 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.14 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
COPY --from=web-builder /build/web/dist ./web/dist

ARG TORCH_CPU_ONLY=1
RUN if [ "$TORCH_CPU_ONLY" = "1" ]; then \
        uv sync --frozen --no-dev && \
        uv pip install --python .venv/bin/python --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cpu torch; \
    else \
        uv sync --frozen --no-dev; \
    fi && rm -rf /root/.cache/uv /root/.cache/pip

VOLUME ["/workspace"]
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health/live || exit 1

# 容器内监听 0.0.0.0，默认强制开启 API 令牌鉴权（FR-A3、架构第 10 节）；工作区由 /workspace 卷挂载
ENTRYPOINT ["uv", "run", "--no-sync", "roboarena", "serve", "--host", "0.0.0.0", "--port", "8000", "--auth", "on", "--set", "workspace.root=\"/workspace\""]
