FROM rust:latest AS builder

WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY migrations ./migrations
# ort links ONNX Runtime statically on linux (the pyke dist ships only
# libonnxruntime.a; copy-dylibs is a no-op), so no runtime dylib to bundle.
RUN cargo build --release

FROM debian:trixie-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl libssl3 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -r -s /bin/false orchestrator

WORKDIR /app
COPY --from=builder /app/target/release/orchestrator /usr/local/bin/orchestrator
COPY --from=builder /app/target/release/orchestrator-maint /usr/local/bin/orchestrator-maint
USER orchestrator
EXPOSE 8088
ENTRYPOINT ["/usr/local/bin/orchestrator"]
