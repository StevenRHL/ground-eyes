# syntax=docker/dockerfile:1
#
# One file, one target per deployable (GE-0027). Built by:
#   .github/workflows/ci.yml       build only, every PR
#   .github/workflows/cd.yml       build and push to GHCR on main
#   .github/workflows/release.yml  versioned images on a v* tag
#   infra/compose.yaml             locally, via `docker compose up`
#
# Build one by hand with:
#   docker build -f infra/docker/Dockerfile --target api -t ge-api:dev .
# (from the repo root: the build context is the whole workspace, because uv
# installs the member packages out of it.)
#
# The uv version is pinned to the one in CI and in .pre-commit-config's
# toolchain, so an image never resolves dependencies differently from a test
# run. The lockfile is authoritative: every sync uses --locked and fails rather
# than silently relocking.

ARG PYTHON_VERSION=3.11
ARG UV_VERSION=0.13.8

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:${PYTHON_VERSION}-slim-bookworm AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH=/app/.venv/bin:$PATH
WORKDIR /app
# A published image should not run as root. uv still syncs as root (it writes
# /app/.venv), and each target drops to this user for its CMD.
RUN useradd --create-home --uid 10001 ground
COPY . .

# One stage per deployable. `--package` installs just that member and its
# dependencies, so the worker image does not carry the viewer's streamlit and
# the viewer does not carry torch. The api image *does* carry torch: it reaches
# it through ge-worker -> dipnet, which is also why ADR 0004 rules out a
# serverless host for it.
#
# The CMDs are the real servers as of GE-0024. Two consequences worth knowing
# before editing them:
#
#   * `docker run --rm <image>` no longer exits - it starts a server. The smoke
#     tests in ci.yml and cd.yml therefore pass an explicit `python -c import`
#     command, which still checks what they were checking. There is no
#     ENTRYPOINT, so a trailing command replaces the CMD cleanly.
#   * the api writes reviews under /app/outputs, which is root-owned while the
#     process is uid 10001, so that directory is created and chowned below.

FROM base AS api
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --package ge-api
# ge_worker.reviews writes to a path relative to the working directory, so a
# review lands in /app/outputs. Without this the first POST /review raises
# PermissionError: /app belongs to root and the server does not.
RUN mkdir -p /app/outputs/reviews && chown -R ground:ground /app/outputs
EXPOSE 8000
USER ground
CMD ["ge-api"]

FROM base AS worker
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --package ge-worker
# One batch interpretation, then exit - not a queue consumer. JobQueue runs in
# the api's own process (ge_worker.jobs), so `Exited (0)` here is the job
# finishing. See the module docstring of ge_worker/__main__.py.
RUN mkdir -p /app/outputs/worker && chown -R ground:ground /app/outputs
USER ground
CMD ["python", "-m", "ge_worker"]

FROM base AS viewer
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --package ge-viewer
EXPOSE 8501
USER ground
# Streamlit writes config and metrics under $HOME, and matplotlib a font cache;
# both are writable for uid 10001 because useradd created /home/ground.
ENV MPLCONFIGDIR=/home/ground/.cache/matplotlib \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
CMD ["streamlit", "run", "/app/apps/viewer/src/ge_viewer/app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
