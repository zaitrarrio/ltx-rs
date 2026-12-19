# syntax=docker/dockerfile:1.7
# Build from the ltx-rs repository root. The final stage deliberately has no base OS.
FROM debian:trixie-slim AS media
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates curl xz-utils nasm libx264-dev pkg-config
RUN rm -f /usr/lib/x86_64-linux-gnu/libx264.so
WORKDIR /src
RUN curl --fail --silent --show-error --location --retry 4 https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz -o ff.tar.xz \
 && echo 'd1406dea139dba8b99409d78222272fe25fe30cc5dad7e11c70874f45e4ed17f  ff.tar.xz' | sha256sum -c - \
 && tar xf ff.tar.xz --strip-components=1 \
 && ./configure --disable-autodetect --disable-everything --disable-debug --disable-doc --disable-network \
    --disable-ffplay --disable-ffprobe --enable-gpl --enable-libx264 --enable-small --enable-ffmpeg \
    --enable-protocol=file --enable-demuxer=yuv4mpegpipe,wav --enable-muxer=mp4 \
    --enable-decoder=rawvideo,pcm_s16le --enable-encoder=libx264,aac \
    --enable-filter=scale,format,aformat,aresample --pkg-config-flags=--static \
 && make -j4 ffmpeg

FROM golang:1.26-trixie AS worker
WORKDIR /src
COPY --from=media /src/ffmpeg /bin/ffmpeg
COPY deploy/gia/worker*.go ./
ENV CGO_ENABLED=0
RUN go test -v worker.go worker_test.go && go build -trimpath -ldflags="-s -w" -o /worker worker.go

# SHA-256 pins are for the official NVIDIA linux/amd64 CUDA 12.8 wheels.
# The build uses those archives only as a source of redistributable shared libraries.
FROM python:3.13-slim-trixie AS cuda
RUN set -eu; \
    printf '%s\n' \
      'nvidia-cublas-cu12==12.8.4.1 --hash=sha256:8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142' \
      'nvidia-cuda-nvrtc-cu12==12.8.93 --hash=sha256:a7756528852ef889772a84c6cd89d41dfa74667e24cca16bb31f8f061e3e9994' \
      'nvidia-cuda-runtime-cu12==12.8.90 --hash=sha256:adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90' >/pins; \
    pip install --no-cache-dir --require-hashes --no-deps --only-binary=:all: --target /w -r /pins; \
    mkdir /libs; cd /libs; \
    cp /w/nvidia/cublas/lib/libcublas.so.12 /w/nvidia/cublas/lib/libcublasLt.so.12 \
       /w/nvidia/cuda_nvrtc/lib/libnvrtc.so.12 /w/nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.8 \
       /w/nvidia/cuda_runtime/lib/libcudart.so.12 .; \
    for lib in libcublas libcublasLt libnvrtc libcudart; do ln -s "$lib.so.12" "$lib.so"; done; \
    ln -s libnvrtc-builtins.so.12.8 libnvrtc-builtins.so; \
    find /w -iname 'license*' -type f -exec cp --parents '{}' /libs/ \;

FROM rust:1-trixie AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/ crates/
ENV CARGO_PROFILE_RELEASE_STRIP=symbols CARGO_PROFILE_RELEASE_PANIC=unwind
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    cargo test --locked --release -p ltx-cli --bin ltx --no-default-features --features cuda serve::tests \
 && cargo build --locked --release -p ltx-cli --bin ltx --no-default-features --features cuda \
 && target/release/ltx serve --help >/dev/null
COPY --from=cuda /libs /rootfs/opt/cuda
COPY --from=worker /worker /rootfs/bin/worker
COPY --from=media /src/ffmpeg /rootfs/bin/ffmpeg
RUN set -eux; \
    cp target/release/ltx /rootfs/bin/ltx; \
    install -d -m 1777 /rootfs/tmp; \
    export LD_LIBRARY_PATH=/rootfs/opt/cuda; \
    for f in /rootfs/bin/ltx /rootfs/bin/ffmpeg /rootfs/opt/cuda/*.so /lib/x86_64-linux-gnu/libstdc++.so.6; do \
      ldd "$f" > /tmp/linked; \
      cat /tmp/linked; \
      if grep -q 'not found' /tmp/linked; then exit 1; fi; \
      awk '/=> \//{print $3} /^[ \t]*\//{print $1}' /tmp/linked >>/tmp/libs; \
    done; \
    for f in $(sort -u /tmp/libs) /lib/x86_64-linux-gnu/libstdc++.so.6 /lib/x86_64-linux-gnu/libdl.so.2 /lib/x86_64-linux-gnu/libpthread.so.0 /lib/x86_64-linux-gnu/librt.so.1; do \
      case "$f" in /rootfs/*) continue;; esac; \
      install -D "$f" "/rootfs$f"; \
    done; \
    chroot /rootfs /bin/ltx serve --help >/dev/null; \
    chroot /rootfs /bin/ffmpeg -version; \
    du -sh /rootfs/opt/cuda; du -sh /rootfs

FROM scratch
COPY --from=build /rootfs/ /
ENV PORT=8080 PORT_HEALTH=8080 MODEL_DIR=/runpod-volume/weights/ltx25-int8 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/opt/cuda:/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu \
    LTX_TEXT_RESIDENT=1 HOME=/tmp CUDA_CACHE_PATH=/tmp/cuda-cache
EXPOSE 8080
USER 65532:65532
ENTRYPOINT ["/bin/worker"]
