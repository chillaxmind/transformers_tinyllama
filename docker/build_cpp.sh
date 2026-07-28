#!/usr/bin/env bash
# Build the C++ binaries (build_engine, trt_runner) inside the container.
# Run this from the project root (/workspace/transformers_tinyllama) after
# launching the container via docker/launch.sh.
set -euo pipefail

PROJECT_ROOT="${TRANSFORMERS_TINYLLAMA_ROOT:-$(pwd)}"
TRT_LIB_DIR="${TRT_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"

echo "Building C++ in ${PROJECT_ROOT}"
echo "TRT_LIB_DIR: ${TRT_LIB_DIR}"

cd "$PROJECT_ROOT"
cmake -B build -S cpp -DTRT_LIB_DIR="$TRT_LIB_DIR"
cmake --build build -- -j"$(nproc)"

echo "Built:"
ls -la build/out/ 2>/dev/null || echo "  (no binaries in build/out/ — check CMakeLists.txt targets)"
