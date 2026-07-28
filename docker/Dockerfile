# Dockerfile for the transformers_tinyllama determinism harness.
#
# Extends the reference sample's base image (trt-dynamic-reshape:latest), which
# already provides:
#   - nvidia/cuda:13.3-devel-ubuntu22.04
#   - TensorRT 11.1.0.106 (libs at /usr/lib/x86_64-linux-gnu, headers at /usr/include)
#   - cmake 3.31
#   - nlohmann/json (fetched by the reference's CMake, headers cached)
#
# Prerequisite: build the reference image first from
#   ~/puffer/third/trt-dynamic-reshape-sample  via  docker/build.sh
#
# Layers added here:
#   - Python 3.11 + pip
#   - Python ML stack: torch (CUDA-matched), transformers, safetensors,
#     sentencepiece (Python), numpy, pyyaml
#   - C++ libsentencepiece-dev (for the runner's tokenizer)
#
# Both SentencePiece installs are PINNED to the same version so a version skew
# cannot become a tokenizer-parity confound.

ARG BASE_IMAGE=trt-dynamic-reshape:latest
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-c"]

ENV DEBIAN_FRONTEND=noninteractive

# The reference image runs as trtuser (uid/gid 1000 by default). Switch to root
# to install system packages, then drop back.
USER root

# --- Python 3.10 + pip + C++ SentencePiece dev headers/library --------------
# Ubuntu 22.04 ships Python 3.10 by default; torch 2.13 cu130 works on 3.10.
# (We avoid python3.11 here because the 22.04 package is 3.11.0rc1, which
# lacks sys.get_int_max_str_digits and breaks torch 2.13's polyfills.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    libsentencepiece-dev \
    && rm -rf /var/lib/apt/lists/*

# Make python3.10 the default python3/python.
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1
RUN python3 -m pip install --upgrade pip

# --- Python ML stack (pinned) ----------------------------------------------
# torch is installed CUDA-matched; the base image is CUDA 13.3, so use the
# cu130 wheel index. Pin versions for reproducibility.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130
RUN python3 -m pip install --no-cache-dir \
    --index-url ${TORCH_INDEX_URL} \
    torch==2.13.0

# Pin sentencepiece on BOTH sides to the same version. The C++ lib version is
# whatever apt provided (recorded in env.json at runtime); the Python package
# is pinned here to match it as closely as possible.
ARG SENTENCEPIECE_PY_VERSION=0.2.0
RUN SP_CPP_VERSION=$(dpkg -s libsentencepiece-dev 2>/dev/null | awk '/^Version:/{print $2}') && \
    echo "C++ libsentencepiece-dev version: ${SP_CPP_VERSION}" && \
    python3 -m pip install --no-cache-dir \
    sentencepiece==${SENTENCEPIECE_PY_VERSION} \
    transformers \
    safetensors \
    numpy \
    pyyaml \
    accelerate

# --- Environment ------------------------------------------------------------
# Inherit TRT_LIBPATH / LD_LIBRARY_PATH from the base image.
ENV TT_TRANSFORMERS_REPO=/workspace/transformers_repo
ENV TT_PCA_DIR=/workspace/transformers_repo/pca

WORKDIR /workspace

# Drop back to the non-root user from the base image.
USER trtuser
RUN ["/bin/bash"]
