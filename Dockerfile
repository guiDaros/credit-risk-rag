# The API only. The trained model and the policy chunks are mounted at /app/models.
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime, which the slim image does not have.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first, so that a change to the source does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev --no-editable --no-cache

# The API does not embed anything, so it downloads no model.
RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["/app/.venv/bin/creditrag", "serve", "--host", "0.0.0.0", "--port", "8000"]
