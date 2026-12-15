# syntax=docker/dockerfile:1
# SPDX-FileCopyrightText: Copyright (c) <2026> NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

ARG PYTHON_VERSION=3.12
ARG IMAGE_SOURCE="https://github.com/NVIDIA/cutile-python"

# =============================================================================
# BASE STAGE - Ubuntu base with Python from deadsnakes PPA
# =============================================================================
FROM ubuntu:22.04 AS base

ARG PYTHON_VERSION
ARG IMAGE_SOURCE
LABEL org.opencontainers.image.source="${IMAGE_SOURCE}"

ENV DEBIAN_FRONTEND=noninteractive

# Runtime package for the free-threaded build is python<version>-nogil; Dev package is python<version>-dev.
RUN case "${PYTHON_VERSION}" in \
        *t) PKG_RUNTIME="python${PYTHON_VERSION%t}-nogil"; PKG_DEV="python${PYTHON_VERSION%t}-dev" ;; \
        *)  PKG_RUNTIME="python${PYTHON_VERSION}"; PKG_DEV="python${PYTHON_VERSION}-dev" ;; \
    esac && \
    apt-get update && \
    apt-get install -y --no-install-recommends gnupg2 curl ca-certificates && \
    curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0xBA6932366A755776" | gpg --dearmor -o /usr/share/keyrings/deadsnakes.gpg && \
    echo "deb [signed-by=/usr/share/keyrings/deadsnakes.gpg] http://ppa.launchpad.net/deadsnakes/ppa/ubuntu jammy main" > /etc/apt/sources.list.d/deadsnakes-ppa.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ${PKG_RUNTIME} \
        ${PKG_DEV} && \
    curl -sS https://bootstrap.pypa.io/get-pip.py | python${PYTHON_VERSION} - pip==26.2.2 && \
    ln -sf /usr/bin/python${PYTHON_VERSION} /usr/bin/python3 && \
    ln -sf /usr/bin/python3 /usr/bin/python && \
    ln -s /usr/local/bin/pip /usr/bin/pip && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# =============================================================================
# LINT STAGE - Lightweight image for linting only
# =============================================================================
FROM base AS lint

RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir flake8==7.3.0 twine==6.2.0 requests==2.32.5

# =============================================================================
# CTK STAGE - CUDA Toolkit components from public repos
# =============================================================================
FROM ubuntu:22.04 AS ctk

ARG ARCH=x86_64

RUN apt-get update && apt-get install -y --no-install-recommends wget gnupg2 ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN CUDA_ARCH=$([ "${ARCH}" = "aarch64" ] && echo "sbsa" || echo "x86_64") && \
    wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/${CUDA_ARCH}/cuda-keyring_1.1-1_all.deb && \
    dpkg -i cuda-keyring_1.1-1_all.deb && \
    apt-get update && \
    apt-get -y install --no-install-recommends \
        cuda-tileiras-13.1 \
        cuda-compiler-13.1 \
        cuda-tileiras-13.2 \
        cuda-compiler-13.2 \
        cuda-tileiras-13.3 \
        cuda-compiler-13.3 \
        cuda-tileiras-13.4 \
        cuda-compiler-13.4 \
        cuda-tileiras-13.5 \
        cuda-compiler-13.5 \
        && \
    rm -rf /var/lib/apt/lists/* cuda-keyring_1.1-1_all.deb

# =============================================================================
# BUILD STAGE - For building wheels
# =============================================================================
FROM base AS build

ARG XLA_REV=b6f37ab7767f428fd6f993de5e211643d47d4deb

COPY --from=ctk /usr/local/cuda/include /usr/local/cuda/include
COPY --from=ctk /usr/local/cuda/nvvm/include /usr/local/cuda/nvvm/include

RUN apt-get update && \
    apt-get install -y --no-install-recommends git cmake build-essential && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir setuptools==84.0.0

# DLPACK
RUN git clone --depth 1 --branch v1.1 https://github.com/dmlc/dlpack.git /workspace/3rdparty/dlpack
ENV CUDA_TILE_CMAKE_DLPACK_PATH=/workspace/3rdparty/dlpack

ENV CUDA_TILE_CMAKE_XLA_PATH=/workspace/3rdparty/xla
COPY .github/docker/scripts/fetch-xla.sh ./
RUN ./fetch-xla.sh ${CUDA_TILE_CMAKE_XLA_PATH} ${XLA_REV}

# =============================================================================
# TEST STAGE - For running tests with GPU support
# =============================================================================
FROM base AS test

ENV NVIDIA_VISIBLE_DEVICES="all" \
    NVIDIA_DRIVER_CAPABILITIES="compute,utility" \
    MELLANOX_VISIBLE_DEVICES="all"

RUN apt-get update && \
    apt-get install -y --no-install-recommends git numactl vim && \
    rm -rf /var/lib/apt/lists/*


COPY --from=ctk /usr/local/cuda-13.1/bin/tileiras /usr/local/cuda-13.1/bin/tileiras
COPY --from=ctk /usr/local/cuda-13.1/bin/ptxas /usr/local/cuda-13.1/bin/ptxas
COPY --from=ctk /usr/local/cuda-13.1/nvvm/lib64 /usr/local/cuda-13.1/nvvm/lib64

COPY --from=ctk /usr/local/cuda-13.2/bin/tileiras /usr/local/cuda-13.2/bin/tileiras
COPY --from=ctk /usr/local/cuda-13.2/bin/ptxas /usr/local/cuda-13.2/bin/ptxas
COPY --from=ctk /usr/local/cuda-13.2/nvvm/lib64 /usr/local/cuda-13.2/nvvm/lib64

COPY --from=ctk /usr/local/cuda-13.3/bin/tileiras /usr/local/cuda-13.3/bin/tileiras
COPY --from=ctk /usr/local/cuda-13.3/bin/ptxas /usr/local/cuda-13.3/bin/ptxas
COPY --from=ctk /usr/local/cuda-13.3/nvvm/lib64 /usr/local/cuda-13.3/nvvm/lib64

COPY --from=ctk /usr/local/cuda-13.4/bin/tileiras /usr/local/cuda-13.4/bin/tileiras
COPY --from=ctk /usr/local/cuda-13.4/bin/tileirdisasm /usr/local/cuda-13.4/bin/tileirdisasm
COPY --from=ctk /usr/local/cuda-13.4/bin/ptxas /usr/local/cuda-13.4/bin/ptxas
COPY --from=ctk /usr/local/cuda-13.4/nvvm/lib64 /usr/local/cuda-13.4/nvvm/lib64

COPY --from=ctk /usr/local/cuda-13.5/bin/tileiras /usr/local/cuda-13.5/bin/tileiras
COPY --from=ctk /usr/local/cuda-13.5/bin/tileirdisasm /usr/local/cuda-13.5/bin/tileirdisasm
COPY --from=ctk /usr/local/cuda-13.5/bin/ptxas /usr/local/cuda-13.5/bin/ptxas
COPY --from=ctk /usr/local/cuda-13.5/nvvm/lib64 /usr/local/cuda-13.5/nvvm/lib64

RUN --mount=type=bind,source=test/requirements.txt,target=/tmp/test-requirements.txt \
    pip install --no-cache-dir -r /tmp/test-requirements.txt

# =============================================================================
# DOCS STAGE - For building documentation
# =============================================================================
FROM base AS docs

RUN apt-get update && \
    apt-get install -y --no-install-recommends make && \
    rm -rf /var/lib/apt/lists/*

RUN --mount=type=bind,source=docs/requirements.txt,target=/tmp/requirements.txt \
    pip install --no-cache-dir -r /tmp/requirements.txt
