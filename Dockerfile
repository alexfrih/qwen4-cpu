# syntax=docker/dockerfile:1
# Cross-platform pure-CPU x86_64 container for Qwen4-35B-A3B (Linux x86_64 / Windows x86_64 Docker Desktop)
# Bundles both portable AVX2 and AVX-512 engines (auto-selected at runtime via /proc/cpuinfo)
# plus the zero-dependency Web Chat and local web search.

FROM ubuntu:22.04 AS runtime

ARG REPO_SLUG=alexfrih/qwen4-cpu
ARG RELEASE_TAG=v1.0.0
ARG AVX2_SHA256=b864b0bf1513cef41be4a2859970b4b2d8dc24e1feafa89d53489d5d4dc003b5
ARG AVX512_SHA256=62699630456a95560f749bf00c98ad64999e853cf8af8fd536b148ebf57b9983

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    PORT=8080 \
    BACKEND_PORT=8081 \
    HOST=0.0.0.0 \
    HF_MODEL_REPO=alexfrih/Qwen4-35B-A3B-GSQ3-CPU-GGUF \
    HF_NGRAM_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    VARIANT=base \
    LOW_RAM=auto \
    FULL_VOCAB=0 \
    CODE_VOCAB=0 \
    PARALLEL=1 \
    DRAFT_MODEL="" \
    DFLASH_N_MAX=4 \
    DFLASH_P_MIN=0.35 \
    SPEC_AUTOTUNE=0 \
    CTX=auto \
    THREADS=auto \
    API_KEY="" \
    ALLOW_CUSTOM_BACKEND=0

RUN apt-get update -qq \
    && apt-get install -y -qq --no-install-recommends ca-certificates curl python3 libgomp1 \
    && mkdir -p /app/bin \
    && curl -fsSL "https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/qwen4-server-linux-x86_64-avx2" -o /app/bin/qwen4-server-linux-x86_64-avx2 \
    && curl -fsSL "https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/qwen4-server-linux-x86_64-avx512" -o /app/bin/qwen4-server-linux-x86_64-avx512 \
    && printf '%s  /app/bin/qwen4-server-linux-x86_64-avx2\n%s  /app/bin/qwen4-server-linux-x86_64-avx512\n' "${AVX2_SHA256}" "${AVX512_SHA256}" | sha256sum -c - \
    && chmod +x /app/bin/qwen4-server-* \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY webui/ /app/webui/
COPY scripts/make_shortlist.py /app/scripts/make_shortlist.py
COPY assets/qwen4-cpu-mark.svg assets/how-it-works.png /app/assets/
COPY docker-entrypoint.sh /app/docker-entrypoint.sh

RUN chmod +x /app/docker-entrypoint.sh

VOLUME ["/data"]
EXPOSE 8080

ENTRYPOINT ["/app/docker-entrypoint.sh"]
