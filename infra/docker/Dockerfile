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
# dependencies, so the api image does not carry dipnet's numpy/matplotlib
# stack and the worker image does not carry the viewer's.
#
# The CMDs are placeholders because the packages are still placeholders
# (MVP.md section 10: the service arrives with GE-0022, the viewer with
# GE-0023). Each one imports its package and exits 0, which is a real check
# that the image is installed correctly - and it is what `docker compose up`
# runs today. Replace them with `uvicorn ge_api.app:app --host 0.0.0.0` and
# `streamlit run ...` as those tickets land; nothing else here has to change.

FROM base AS api
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --package ge-api
EXPOSE 8000
USER ground
CMD ["python", "-c", "import ge_api; print('ge-api image ok; the FastAPI app lands with GE-0022')"]

FROM base AS worker
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --package ge-worker
USER ground
CMD ["python", "-c", "import ge_worker; print('ge-worker image ok; the job runner lands with GE-0022')"]

FROM base AS viewer
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --package ge-viewer
EXPOSE 8501
USER ground
CMD ["python", "-c", "import ge_viewer; print('ge-viewer image ok; the Streamlit app lands with GE-0023')"]
