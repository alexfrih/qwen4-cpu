# syntax=docker/dockerfile:1
# Cross-platform pure-CPU x86_64 container for Qwen4-35B-A3B (Linux x86_64 / Windows x86_64 Docker Desktop)
# Bundles portable AVX2, AVX2+VNNI, and AVX-512 engines (auto-selected at runtime via /proc/cpuinfo)
# plus the zero-dependency Web Chat and local web search.

FROM ubuntu:22.04 AS runtime

ARG REPO_SLUG=alexfrih/qwen4-cpu
ARG RELEASE_TAG=v1.2.0
ARG AVX2_SHA256=c7c6ac7dd76f631ab9b23251724a20d7db5c5fa78d029f2d668e785784842c3d
ARG AVX2_VNNI_SHA256=52c5a7146accb3cc3daffa36b03a24457f2f38cc052539f6e5c2133b8149b1a8
ARG AVX512_SHA256=db08959064b81dd5eb5b4386e436f037107272eb8c65c36a98ce8f93ba2e2734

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
    && curl -fsSL "https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/qwen4-server-linux-x86_64-avx2-vnni" -o /app/bin/qwen4-server-linux-x86_64-avx2-vnni \
    && curl -fsSL "https://github.com/${REPO_SLUG}/releases/download/${RELEASE_TAG}/qwen4-server-linux-x86_64-avx512" -o /app/bin/qwen4-server-linux-x86_64-avx512 \
    && printf '%s  /app/bin/qwen4-server-linux-x86_64-avx2\n%s  /app/bin/qwen4-server-linux-x86_64-avx2-vnni\n%s  /app/bin/qwen4-server-linux-x86_64-avx512\n' "${AVX2_SHA256}" "${AVX2_VNNI_SHA256}" "${AVX512_SHA256}" | sha256sum -c - \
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
