#!/usr/bin/env bash
# Build the transformers_tinyllama Docker image.
# Extends the reference sample's base image (trt-dynamic-reshape), which must
# be built first from ~/puffer/third/trt-dynamic-reshape-sample via docker/build.sh.
set -euo pipefail

arg_dockerfile=docker/Dockerfile
arg_imagename=transformers-tinyllama
arg_base=trt-dynamic-reshape:latest
arg_help=0

while [[ "$#" -gt 0 ]]; do case $1 in
  --file) arg_dockerfile="$2"; shift;;
  --tag) arg_imagename="$2"; shift;;
  --base) arg_base="$2"; shift;;
  -h|--help) arg_help=1;;
  *) echo "Unknown parameter: $1"; echo "For help: $0 --help"; exit 1;;
esac; shift; done

if [ "$arg_help" -eq 1 ]; then
    echo "Usage: $0 [options]"
    echo " --help or -h      : Print this help menu."
    echo " --file  <file>    : Dockerfile to use (default: docker/Dockerfile)."
    echo " --tag   <name>    : Image name (default: transformers-tinyllama)."
    echo " --base  <image>   : Base image to extend (default: trt-dynamic-reshape:latest)."
    echo "                     Build it first from ~/puffer/third/trt-dynamic-reshape-sample."
    exit 0
fi

if ! docker image inspect "$arg_base" >/dev/null 2>&1; then
    echo "ERROR: base image '$arg_base' not found."
    echo "Build it first from ~/puffer/third/trt-dynamic-reshape-sample via docker/build.sh"
    exit 1
fi

docker_args="-f $arg_dockerfile --build-arg BASE_IMAGE=$arg_base --build-arg uid=$(id -u) --build-arg gid=$(id -g) --tag=$arg_imagename ."

echo "Building container:"
echo "> docker build $docker_args"
docker build $docker_args
