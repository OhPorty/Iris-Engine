# syntax=docker/dockerfile:1.19
# Builds a server with your model adapter in it, or the demo without one. See "Run in a container" in README.md.
#
#   docker build -t iris --build-context adapter=../iris-mymodel .

# Replaced by --build-context. Not empty, because Docker's cache can mistake an empty folder for another adapter.
FROM scratch AS adapter
COPY LICENSE-MIT /no-adapter

FROM rust:1-trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build python3
# Adapters refer to Iris as ../iris-engine.
WORKDIR /src/iris-engine
COPY . .
COPY --from=adapter --exclude=target --exclude=models --exclude=cache --exclude=.git . /src/adapter/
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/target \
    set -e; export CARGO_TARGET_DIR=/target; \
    if [ -f /src/adapter/Cargo.toml ]; then \
        cd /src/adapter; cargo build --release --bins; \
        name=$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json, sys; \
bins = [t["name"] for p in json.load(sys.stdin)["packages"] for t in p["targets"] if "bin" in t["kind"]]; \
sys.exit("the adapter must have exactly one program, not %d" % len(bins)) if len(bins) != 1 else print(bins[0])'); \
        cp "/target/release/$name" /iris; \
    else \
        cargo build --release -p iris-server --example demo; cp /target/release/examples/demo /iris; \
    fi

FROM debian:trixie-slim
# The Vulkan loader, drivers for AMD and Intel, and what NVIDIA's driver needs. That one comes from the host.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libegl1 libx11-6 libxext6 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data/models /data/cache && chown -R 1000:1000 /data
COPY --from=build /iris /usr/local/bin/iris
COPY container.json /etc/iris/config.json
# Tells Vulkan about NVIDIA's driver, which `docker run --gpus` mounts without this file.
COPY container-nvidia.json /etc/vulkan/icd.d/nvidia_icd.json
# Vulkan counts as graphics, even when nothing is drawn.
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,graphics,utility
USER 1000:1000
WORKDIR /data
VOLUME /data
EXPOSE 7878
ENTRYPOINT ["iris"]
CMD ["serve", "/etc/iris/config.json"]
