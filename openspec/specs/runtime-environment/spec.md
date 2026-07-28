## ADDED Requirements

### Requirement: Single pinned Docker image

The runtime SHALL be a single Docker image built from `docker/Dockerfile`. The image SHALL layer on top of the reference sample's base (`nvidia/cuda:<CUDA_VERSION>-devel-ubuntu22.04` + apt deps + TensorRT 11.1.0.106 libs/headers + cmake 3.31) by adding: Python 3.11 + pip, the Python ML stack (torch CUDA-matched, transformers, safetensors, sentencepiece, numpy, pyyaml), and the C++ `libsentencepiece-dev` headers/library for the runner.

#### Scenario: Image builds with all layers

- **WHEN** `docker/build.sh` is run
- **THEN** a single image is produced containing CUDA, TensorRT, cmake, the Python ML stack, and both Python and C++ SentencePiece installs

### Requirement: Pinned SentencePiece versions

The Dockerfile SHALL pin both the Python `sentencepiece` package version and the C++ `libsentencepiece-dev` version. A SentencePiece version skew between the two installs is a tokenizer-parity confound and SHALL be prevented.

#### Scenario: Both SentencePiece installs are pinned

- **WHEN** the image is built
- **THEN** the Python `sentencepiece` package and the C++ `libsentencepiece-dev` are installed at pinned versions recorded in the Dockerfile

### Requirement: Docker build and launch scripts

The runtime SHALL provide `docker/build.sh` (builds the image, accepting `--cuda <version>` and uid/gid build args, mirroring the reference sample) and `docker/launch.sh` (runs the container with `--gpus all`, mounts the project at `/workspace/transformers_tinyllama`, mounts the HF cache, sets path env vars, drops to an interactive shell).

#### Scenario: Build the image

- **WHEN** the user runs `docker/build.sh`
- **THEN** the image `transformers-tinyllama:latest` is built with the host user's uid/gid

#### Scenario: Launch the container

- **WHEN** the user runs `docker/launch.sh`
- **THEN** a container starts with GPU access, the project mounted at `/workspace/transformers_tinyllama`, the HF cache mounted, and `TRANSFORMERS_TINYLLAMA_ROOT` / `TT_ENGINES_DIR` / `HF_HOME` env vars set

### Requirement: In-container C++ build script

The runtime SHALL provide `docker/build_cpp.sh` that runs inside the container and builds the C++ binaries (`build_engine`, `trt_runner`) via CMake + make, outputting to `build/out/`. The script SHALL pass `TRT_LIB_DIR` and resolve SentencePiece via CMake `find_package`.

#### Scenario: Build C++ inside the container

- **WHEN** the user runs `docker/build_cpp.sh` inside the launched container
- **THEN** `build/out/build_engine` and `build/out/trt_runner` are produced
- **AND** the build links against the container's TensorRT and SentencePiece

### Requirement: Volume layout

The launch script SHALL mount the project directory at `/workspace/transformers_tinyllama` and the host HF cache at `/root/.cache/huggingface` (so TinyLlama's weights download once, not per container start). The `engines/` directory SHALL live inside the project mount (persisted, gitignored).

#### Scenario: Project and HF cache are mounted

- **WHEN** the container launches
- **THEN** the project source is available at `/workspace/transformers_tinyllama` and the HF cache at `/root/.cache/huggingface`
- **AND** edits inside the container are reflected on the host via the project mount

### Requirement: Engines are mount-only and gitignored

Serialized `.engine` files SHALL be stored in the `engines/` directory inside the project mount, gitignored, and SHALL NOT be committed to git. Reproducibility SHALL be by `build.json` (committed) plus the pinned image hash plus the GPU — the engine is rebuilt deterministically from `build.json` when missing.

#### Scenario: Engine is not committed

- **WHEN** the user runs `git status`
- **THEN** the `engines/` directory does not appear as tracked content (it is gitignored)

#### Scenario: Engine is rebuilt from build.json

- **WHEN** an engine referenced by a committed `build.json` is missing
- **THEN** the builder reproduces it from `build.json` given the same pinned image and GPU

### Requirement: Host-runnable without Docker

The harness and C++ binaries SHALL be runnable on a host with TensorRT installed and no Docker, by setting the path env vars (`TRANSFORMERS_TINYLLAMA_ROOT`, `TRT_RUNNER_BIN`, `BUILD_ENGINE_BIN`, `TT_ENGINES_DIR`, `HF_HOME`, `TT_TRANSFORMERS_REPO`, `TT_PCA_DIR`) or relying on cwd defaults. No Docker detection or container-specific branching SHALL exist in the harness or runner code.

#### Scenario: Full harness run on host

- **WHEN** the user sets the path env vars on a host with TRT and runs `python -m harness.run ...`
- **THEN** the harness spawns `trt_runner` from the resolved path and executes the matrix without Docker

### Requirement: env.json records the environment identity

The `env.json` report artifact SHALL record the Docker image hash (when run in Docker), the host GPU model and driver (via `nvidia-smi`), TRT version, CUDA version, Python/torch/transformers/sentencepiece versions, the project git sha, and a timestamp. This is the reproducibility identifier for the run.

#### Scenario: env.json identifies the environment

- **WHEN** a harness run completes
- **THEN** `env.json` contains enough information to identify the exact image, GPU, driver, and library versions used
- **AND** a second run with the same `env.json` fields and the same engine produces the same results

### Requirement: CUDA version override

The Docker build SHALL accept a CUDA version override (e.g. `--cuda 12.9.0`) mirroring the reference sample, defaulting to 13.3.0. The chosen CUDA version SHALL be recorded in `env.json`.

#### Scenario: Build with a non-default CUDA version

- **WHEN** the user runs `docker/build.sh --cuda 12.9.0`
- **THEN** the image is built against CUDA 12.9.0 and the matching TensorRT tarball
- **AND** `env.json` from runs in that container records `cuda_version: 12.9.0`
