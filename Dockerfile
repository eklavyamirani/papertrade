# syntax=docker/dockerfile:1
# python:3.12-slim, pinned by digest (update deliberately).
ARG PYTHON=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ${PYTHON} AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY pyproject.toml README.md /src/
COPY src /src/src
RUN /opt/venv/bin/pip install /src

FROM ${PYTHON}
COPY --from=build /opt/venv /opt/venv
# The root filesystem is read-only on the platform; only /tmp is writable
# (yfinance keeps its timezone cache under XDG_CACHE_HOME).
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp XDG_CACHE_HOME=/tmp/cache PORT=8080
WORKDIR /tmp
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["papertrade"]
