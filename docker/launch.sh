#!/usr/bin/env bash
# Launch an interactive container with GPU access, the project mounted, and
# the HF cache mounted. Sets path env vars consumed by harness/paths.py.
set -euo pipefail

arg_tag=transformers-tinyllama
arg_gpus=all
arg_help=0

while [[ "$#" -gt 0 ]]; do case $1 in
  --tag) arg_tag="$2"; shift;;
  --gpus) arg_gpus="$2"; shift;;
  -h|--help) arg_help=1;;
  *) echo "Unknown parameter: $1"; echo "For help: $0 --help"; exit 1;;
esac; shift; done

if [ "$arg_help" -eq 1 ]; then
    echo "Usage: $0 [options]"
    echo " --help or -h     : Print this help menu."
    echo " --tag  <image>   : Image to launch (default: transformers-tinyllama)."
    echo " --gpus <spec>    : GPUs visible ('all' or 'none')."
    exit 0
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Host HF cache (download TinyLlama weights once, reuse across container starts).
# Mounted at /workspace/hf_cache so the non-root container user (trtuser) can
# read/write it (the container's /root is not accessible as trtuser).
HF_CACHE_HOST="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE_HOST"

# Local clone of the HuggingFace transformers repo (provides source + pca/).
# Default to ~/puffer/fourth/transformers; override with TRANSFORMERS_REPO_HOST.
TRANSFORMERS_REPO_HOST="${TRANSFORMERS_REPO_HOST:-$HOME/puffer/fourth/transformers}"
if [ ! -d "$TRANSFORMERS_REPO_HOST" ]; then
    echo "WARNING: transformers repo not found at $TRANSFORMERS_REPO_HOST"
    echo "         set TRANSFORMERS_REPO_HOST or the harness pca loader will fail."
fi

# Path env vars consumed by harness/paths.py — no Docker detection in code.
# These mirror the cwd-fallback defaults but pin them explicitly for the
# container so the host and container behave identically.
extra_args=""
if [ "$arg_gpus" != "none" ]; then
    extra_args="$extra_args --gpus $arg_gpus"
fi

docker_args="$extra_args \
  -v ${PROJECT_DIR}:/workspace/transformers_tinyllama \
  -v ${HF_CACHE_HOST}:/workspace/hf_cache \
  -v ${TRANSFORMERS_REPO_HOST}:/workspace/transformers_repo:ro \
  -e TRANSFORMERS_TINYLLAMA_ROOT=/workspace/transformers_tinyllama \
  -e TT_ENGINES_DIR=/workspace/transformers_tinyllama/engines \
  -e HF_HOME=/workspace/hf_cache \
  -e TT_TRANSFORMERS_REPO=/workspace/transformers_repo \
  -e TT_PCA_DIR=/workspace/transformers_repo/pca \
  --rm -it ${arg_tag}:latest"

echo "Launching container:"
echo "> docker run $docker_args"
docker run $docker_args
