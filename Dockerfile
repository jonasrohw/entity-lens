FROM ghcr.io/astral-sh/uv:0.9.27-debian-slim@sha256:092677a252ebca5690c1c663c7354a8a44b7af0a71f93e3b3a4c210ba81e77fb
ENV UV_LINK_MODE=copy UV_PYTHON_INSTALL_DIR=/opt/python
RUN apt-get update && apt-get install --yes --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /entity-lens
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-install-project
COPY . .
RUN uv sync --locked
ENTRYPOINT ["./reproduce.sh"]
CMD ["all"]
