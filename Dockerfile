# SPDX-License-Identifier: AGPL-3.0-or-later
# Clean build and verification Dockerfile for banz-gaudi-compiler.
#
# Usage (CPU-only build & CTest):
#   docker build -t banz-gaudi-compiler:latest .
#   docker run --rm --cpus=8 banz-gaudi-compiler:latest
#
# Usage (with Intel Gaudi 2 SDK base image for TPC-C kernel builds):
#   docker build --build-arg BASE_IMAGE=<gaudi2-sdk-image> -t banz-gaudi-compiler:gaudi2 .

ARG BASE_IMAGE=ubuntu:24.04
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    ninja-build \
    python3 \
    python3-pip \
    binutils \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/banz-gaudi-compiler

COPY CMakeLists.txt LICENSE COMMERCIAL_LICENSE.md NOTICE README.md ARCHITECTURE.md ./
COPY engine/ ./engine/
COPY kernels/ ./kernels/
COPY tpc_kernels/ ./tpc_kernels/
COPY tests/ ./tests/
COPY tools/ ./tools/
COPY models/ ./models/

# Compile TPC-C kernels automatically if tpc-clang is present in the base image
RUN set -euo pipefail; \
    if [ -x /opt/habanalabs/bin/tpc-clang ]; then \
      mkdir -p /opt/banz-gaudi-compiler/build/tpc_elfs; \
      for src in /opt/banz-gaudi-compiler/kernels/src/*.c /opt/banz-gaudi-compiler/tpc_kernels/*.c; do \
        base="$(basename "$src" .c)"; \
        extra_flags=""; \
        if [ "$base" = "banz_mxfp4_weight_unpack_sram" ]; then \
          extra_flags="-mllvm --pre-RA-sched=vliw-td"; \
        elif [ "$base" = "banz_splitkv_int4_attn_bf16" ]; then \
          extra_flags="-DSKV_NO_L0CS"; \
        fi; \
        /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 $extra_flags \
          -Wall -Wextra -Werror -I/opt/banz-gaudi-compiler/kernels/src -I/opt/banz-gaudi-compiler/kernels/common \
          -c "$src" -o "/opt/banz-gaudi-compiler/build/tpc_elfs/${base}.o"; \
        meta4="$(readelf -x .tpc_metadata "/opt/banz-gaudi-compiler/build/tpc_elfs/${base}.o" 2>/dev/null | awk '/0x00000000/{print substr($3,1,2); exit}')"; \
        if [ "${meta4:-00}" != "00" ]; then \
          echo "ERROR: ${base}.o has non-zero SFU LUT metadata 0x${meta4}" >&2; \
          exit 1; \
        fi; \
      done; \
    fi

# Build C++20 compiler library and CTest binaries (capped to 8 threads)
RUN cmake -S /opt/banz-gaudi-compiler -B /opt/banz-gaudi-compiler/build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/banz-gaudi-compiler/build/linux-x86_64 -j 8

ENV LD_LIBRARY_PATH="/opt/banz-gaudi-compiler/build/linux-x86_64:/usr/lib/habanalabs"

CMD ["ctest", "--test-dir", "/opt/banz-gaudi-compiler/build/linux-x86_64", "--output-on-failure", "-V"]
