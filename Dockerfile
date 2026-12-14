# syntax=docker/dockerfile:1
#
# tsumugi-server with the ggml Vulkan backend
#
ARG DEBIAN_VERSION=trixie
ARG RUST_VERSION=1.90.0
ARG CMAKE_BUILD_PARALLEL_LEVEL=""
ARG CARGO_BUILD_JOBS=""
ARG SCCACHE_VERSION=0.21.0
ARG SCCACHE_SHA256=178e37c0b0d48f8f95f72b6ea9e1f2c1327be93822dc98de36d25c851dc65c80

FROM debian:${DEBIAN_VERSION}-slim AS builder-base

ARG RUST_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_NET_RETRY=10 \
    CARGO_TERM_COLOR=never

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        pkg-config \
        build-essential \
        cmake \
        ninja-build \
        clang \
        libclang-dev \
        libgomp1 \
        libvulkan-dev \
        glslc \
        spirv-headers \
        glslang-tools

ENV PATH="/root/.cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain "${RUST_VERSION}" \
    && rustc --version && cargo --version

ARG SCCACHE_VERSION
ARG SCCACHE_SHA256
RUN curl -fsSL "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz" -o /tmp/sccache.tar.gz \
    && echo "${SCCACHE_SHA256}  /tmp/sccache.tar.gz" | sha256sum -c - \
    && tar xzf /tmp/sccache.tar.gz -C /tmp \
    && install -m755 "/tmp/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl/sccache" /usr/local/bin/sccache \
    && rm -rf /tmp/sccache.tar.gz "/tmp/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl" \
    && sccache --version

# Shared build driver
RUN cat > /usr/local/bin/tsumugi-build <<'SCRIPT_EOF' && chmod +x /usr/local/bin/tsumugi-build
#!/bin/sh
# Usage: tsumugi-build <deps|app> <CMAKE_JOBS> <CARGO_JOBS>
set -eu
MODE=$1
OPT_CMAKE_JOBS=$2
OPT_CARGO_JOBS=$3
if [ -f /run/secrets/sccache_webdav_endpoint ]; then
    SCCACHE_WEBDAV_ENDPOINT="$(cat /run/secrets/sccache_webdav_endpoint)"
    export SCCACHE_WEBDAV_ENDPOINT
    if [ -f /run/secrets/sccache_webdav_username ]; then SCCACHE_WEBDAV_USERNAME="$(cat /run/secrets/sccache_webdav_username)"; export SCCACHE_WEBDAV_USERNAME; fi
    if [ -f /run/secrets/sccache_webdav_password ]; then SCCACHE_WEBDAV_PASSWORD="$(cat /run/secrets/sccache_webdav_password)"; export SCCACHE_WEBDAV_PASSWORD; fi
    if [ -f /run/secrets/sccache_webdav_token ]; then SCCACHE_WEBDAV_TOKEN="$(cat /run/secrets/sccache_webdav_token)"; export SCCACHE_WEBDAV_TOKEN; fi
    echo "sccache: WebDAV backend selected via secret (credentials never logged), PROPFIND probe"
    if [ -f /run/secrets/sccache_webdav_username ] && [ -f /run/secrets/sccache_webdav_password ]; then
        curl --max-time 15 -fsS -X PROPFIND -H "Depth: 0" -u "$SCCACHE_WEBDAV_USERNAME:$SCCACHE_WEBDAV_PASSWORD" "$SCCACHE_WEBDAV_ENDPOINT" >/dev/null || { echo "sccache WebDAV endpoint unreachable; refusing silent fallback" >&2; exit 1; }
    elif [ -f /run/secrets/sccache_webdav_token ]; then
        curl --max-time 15 -fsS -X PROPFIND -H "Depth: 0" -H "Authorization: Bearer $SCCACHE_WEBDAV_TOKEN" "$SCCACHE_WEBDAV_ENDPOINT" >/dev/null || { echo "sccache WebDAV endpoint unreachable; refusing silent fallback" >&2; exit 1; }
    else
        curl --max-time 15 -fsS -X PROPFIND -H "Depth: 0" "$SCCACHE_WEBDAV_ENDPOINT" >/dev/null || { echo "sccache WebDAV endpoint unreachable; refusing silent fallback" >&2; exit 1; }
    fi
    export RUSTC_WRAPPER=sccache
    export CMAKE_C_COMPILER_LAUNCHER=sccache
    export CMAKE_CXX_COMPILER_LAUNCHER=sccache
fi
CARGO_INCREMENTAL=0; export CARGO_INCREMENTAL
CARGO_TARGET_DIR=/src/target; export CARGO_TARGET_DIR
if [ -z "$OPT_CMAKE_JOBS" ]; then OPT_CMAKE_JOBS=$(nproc); fi
if [ -z "$OPT_CARGO_JOBS" ]; then OPT_CARGO_JOBS=$(nproc); fi
CMAKE_BUILD_PARALLEL_LEVEL="$OPT_CMAKE_JOBS"; export CMAKE_BUILD_PARALLEL_LEVEL
CARGO_BUILD_JOBS="$OPT_CARGO_JOBS"; export CARGO_BUILD_JOBS
echo "parallelism: CMAKE_BUILD_PARALLEL_LEVEL=$OPT_CMAKE_JOBS CARGO_BUILD_JOBS=$OPT_CARGO_JOBS"
cargo build --locked --release -p tsumugi-server -p tsumugi-ggml --features vulkan
if [ "$MODE" = "deps" ]; then
    cargo clean --locked --release -p tsumugi-server -p tsumugi-ggml
    if [ -e "$CARGO_TARGET_DIR/release/tsumugi-server" ] || [ -e "$CARGO_TARGET_DIR/release/tsumugi-ggml" ]; then echo "stub app output survived clean" >&2; exit 1; fi
    if [ -z "$(ls "$CARGO_TARGET_DIR/release/deps")" ]; then echo "dependency artifacts missing after clean" >&2; exit 1; fi
    echo "deps: stub packages expired, dependencies retained"
else
    mkdir -p /out
    cp "$CARGO_TARGET_DIR/release/tsumugi-server" "$CARGO_TARGET_DIR/release/tsumugi-ggml" /out/
fi
if [ -n "${SCCACHE_WEBDAV_ENDPOINT:-}" ]; then sccache --show-stats || true; fi
SCRIPT_EOF

WORKDIR /src

FROM builder-base AS dependencies

ARG CMAKE_BUILD_PARALLEL_LEVEL
ARG CARGO_BUILD_JOBS

# Keep Cargo's registry and target in the layer exported by cache-to=type=gha,mode=max.
# Only manifests and the lockfile participate in the dependency cache key.
RUN --mount=type=bind,source=Cargo.toml,target=/src/Cargo.toml \
    --mount=type=bind,source=Cargo.lock,target=/src/Cargo.lock \
    --mount=type=bind,source=crates/inference/Cargo.toml,target=/src/crates/inference/Cargo.toml \
    --mount=type=bind,source=crates/server/Cargo.toml,target=/src/crates/server/Cargo.toml \
    --mount=type=secret,id=sccache_webdav_endpoint,required=false \
    --mount=type=secret,id=sccache_webdav_username,required=false \
    --mount=type=secret,id=sccache_webdav_password,required=false \
    --mount=type=secret,id=sccache_webdav_token,required=false \
    mkdir -p crates/inference/src crates/server/src && \
    touch crates/inference/src/lib.rs && \
    printf 'fn main() {}\n' > crates/inference/src/main.rs && \
    printf 'fn main() {}\n' > crates/server/src/main.rs && \
    tsumugi-build deps "${CMAKE_BUILD_PARALLEL_LEVEL}" "${CARGO_BUILD_JOBS}" && \
    rm -rf crates/inference/src crates/server/src

FROM dependencies AS builder

RUN --mount=type=bind,source=Cargo.toml,target=/src/Cargo.toml \
    --mount=type=bind,source=Cargo.lock,target=/src/Cargo.lock \
    --mount=type=bind,source=crates/inference,target=/src/crates/inference \
    --mount=type=bind,source=crates/server,target=/src/crates/server \
    --mount=type=secret,id=sccache_webdav_endpoint,required=false \
    --mount=type=secret,id=sccache_webdav_username,required=false \
    --mount=type=secret,id=sccache_webdav_password,required=false \
    --mount=type=secret,id=sccache_webdav_token,required=false \
    tsumugi-build app "${CMAKE_BUILD_PARALLEL_LEVEL}" "${CARGO_BUILD_JOBS}"

FROM debian:${DEBIAN_VERSION}-slim AS runtime

ARG DEBIAN_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    TSUMUGI_GGML_DEVICE=Vulkan0

RUN echo "deb http://deb.debian.org/debian ${DEBIAN_VERSION}-backports main" > /etc/apt/sources.list.d/backports.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        libgomp1 \
        libvulkan1 \
        libxext6 \
        libegl1 && \
    apt-get install -y --no-install-recommends -t "${DEBIAN_VERSION}-backports" mesa-vulkan-drivers && \
    rm -rf /var/lib/apt/lists/* && ldconfig

RUN useradd --create-home --uid 10000 tsumugi \
    && mkdir -p /models /data \
    && chown -R tsumugi:tsumugi /models /data

COPY --from=builder /out/tsumugi-server /out/tsumugi-ggml /usr/local/bin/

USER tsumugi
WORKDIR /data
EXPOSE 3000
ENTRYPOINT ["tsumugi-server"]
CMD ["--help"]
