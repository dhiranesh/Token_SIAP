# syntax=docker/dockerfile:1

# ==============================================================================
# Build stage (x86_64 / amd64 — simd_dispatch.cpp uses x86 CPUID + xgetbv)
# ==============================================================================
FROM --platform=linux/amd64 debian:bookworm-slim AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src

# Copy only build files needed for the library and executable
COPY CMakeLists.txt ./
COPY include/ ./include/
COPY src/ ./src/
COPY main_v2.cpp ./

RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --target qwen_tokenizer_v2 -j"$(nproc)" \
    && strip build/qwen_tokenizer_v2

# ==============================================================================
# Runtime stage (minimal image, non-root user)
# ==============================================================================
FROM --platform=linux/amd64 debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="Token_SIAP" \
      org.opencontainers.image.description="SIMD-accelerated C++17 Qwen3 BPE tokenizer" \
      org.opencontainers.image.source="https://github.com/dhiranesh/Token_SIAP" \
      org.opencontainers.image.url="https://github.com/dhiranesh/Token_SIAP" \
      org.opencontainers.image.version="0.1.0" \
      org.opencontainers.image.licenses="MIT"

RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid appuser --no-create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/bin /app/work /app/Qwen3_0.6B \
    && chown -R appuser:appuser /app

COPY --from=builder --chown=appuser:appuser /src/build/qwen_tokenizer_v2 /app/bin/qwen_tokenizer_v2

# main_v2.cpp loads ../Qwen3_0.6B/vocab.json and ../Qwen3_0.6B/merges.txt
# relative to the working directory, so /app/work resolves to /app/Qwen3_0.6B.
WORKDIR /app/work
USER appuser

ENTRYPOINT ["/app/bin/qwen_tokenizer_v2"]
