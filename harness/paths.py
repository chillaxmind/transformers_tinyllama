"""Path resolution for the determinism harness.

Single source of truth for all filesystem locations. Every path is env-var
overridable with a cwd-relative default. There are NO `if in_docker:` branches
anywhere — Docker launch.sh sets the env vars; host runs rely on env vars or
cwd defaults. Same code path in both environments.

See runtime-environment spec, "Host-runnable without Docker" requirement.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env_path(var: str, default: Path) -> Path:
    val = os.environ.get(var)
    return Path(val).expanduser() if val else default


# Project root: where this harness package lives.
PROJECT_ROOT = _env_path(
    "TRANSFORMERS_TINYLLAMA_ROOT",
    Path(__file__).resolve().parent.parent,
)

# C++ binaries produced by docker/build_cpp.sh.
TRT_RUNNER = _env_path(
    "TRT_RUNNER_BIN", PROJECT_ROOT / "build" / "out" / "trt_runner"
)
BUILD_ENGINE = _env_path(
    "BUILD_ENGINE_BIN", PROJECT_ROOT / "build" / "out" / "build_engine"
)

# Engines directory (mount-only, gitignored; rebuilt from build.json).
ENGINES_DIR = _env_path("TT_ENGINES_DIR", PROJECT_ROOT / "engines")

# HF cache for model weights.
HF_HOME = _env_path("HF_HOME", Path.home() / ".cache" / "huggingface")

# Local clone of the HuggingFace transformers repo (source + pca/ metadata).
# These are the defaults; configs/models.yaml may override per-model.
TRANSFORMERS_REPO = _env_path(
    "TT_TRANSFORMERS_REPO", Path.home() / "puffer" / "fourth" / "transformers"
)
PCA_DIR = _env_path("TT_PCA_DIR", TRANSFORMERS_REPO / "pca")

# Configs live in the project.
CONFIGS_DIR = PROJECT_ROOT / "configs"


def ensure_dirs() -> None:
    """Create artifact directories that the harness writes to."""
    ENGINES_DIR.mkdir(parents=True, exist_ok=True)
