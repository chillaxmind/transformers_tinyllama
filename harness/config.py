"""Config loading for the determinism harness.

Splits configuration into:
  - model_ref: which model + where its source/metadata live (models.yaml)
  - build_config: engine identity (precision, attn_impl, ...) — changing one
                  requires a different engine
  - runtime_config: a matrix row (batch_size, decoding, ...) — same engine,
                    different driving

See determinism-harness spec, "Build/run config split" requirement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import paths


@dataclass
class ModelRef:
    name: str
    hf_id: str
    architecture: str
    capabilities: list[str]
    transformers_repo: Path
    pca_dir: Path


@dataclass
class BuildConfig:
    precision: str = "fp16"  # fp16 | bf16 | fp32
    attn_impl: str = "sdpa"  # sdpa | eager | flash
    max_batch_size: int = 4
    max_seq_len: int = 2048
    workspace_mb: int = 4096
    debug_outputs: bool = True  # debug engine for preflight + drift map

    def hash_key(self) -> str:
        """A stable string identifying the engine this build config produces."""
        return f"{self.precision}_{self.attn_impl}_mbs{self.max_batch_size}_msl{self.max_seq_len}_ws{self.workspace_mb}_dbg{int(self.debug_outputs)}"


@dataclass
class RuntimeConfig:
    batch_size: int = 1
    pad_side: str = "left"  # left | right
    decoding: str = "greedy"  # greedy | seeded-sample (future)
    seed: int | None = None
    max_new_tokens: int = 64
    device: int = 0
    det_algos: bool = False  # torch.use_deterministic_algorithms(True/False)

    def label(self) -> str:
        s = f"bs{self.batch_size}_{self.decoding}_pad{self.pad_side}"
        if self.seed is not None:
            s += f"_seed{self.seed}"
        if self.det_algos:
            s += "_det"
        return s


@dataclass
class MatrixConfig:
    """A full matrix specification loaded from a matrix TOML/YAML file."""

    model: str = "tinyllama-chat-1.1b"
    build: BuildConfig = field(default_factory=BuildConfig)
    runtimes: list[RuntimeConfig] = field(default_factory=list)
    n_runs: int = 5
    prompts: list[str] = field(default_factory=list)


def load_models_yaml() -> dict[str, ModelRef]:
    raw = yaml.safe_load((paths.CONFIGS_DIR / "models.yaml").read_text())
    defaults = raw.get("defaults", {})
    pca_subdir = defaults.get("pca_subdir", "pca")
    out: dict[str, ModelRef] = {}
    for name, spec in raw.get("models", {}).items():
        # Precedence: per-model override > env var (paths.py) > models.yaml default.
        # Env vars (TT_TRANSFORMERS_REPO / TT_PCA_DIR) win over the models.yaml
        # `defaults.transformers_repo` so the container launch.sh controls paths.
        repo = Path(
            spec.get("transformers_repo", str(paths.TRANSFORMERS_REPO))
        ).expanduser()
        pca_override = spec.get("pca_dir")
        if pca_override:
            pca = Path(pca_override).expanduser()
        elif spec.get("transformers_repo"):
            # Per-model repo override -> derive pca from it.
            pca = repo / str(pca_subdir)
        else:
            # Use the env-var-resolved PCA_DIR (which may point into the mount).
            pca = paths.PCA_DIR
        out[name] = ModelRef(
            name=name,
            hf_id=spec["hf_id"],
            architecture=spec["architecture"],
            capabilities=list(spec.get("capabilities", [])),
            transformers_repo=repo,
            pca_dir=pca,
        )
    return out


def get_model(name: str) -> ModelRef:
    models = load_models_yaml()
    if name not in models:
        raise KeyError(
            f"model '{name}' not in configs/models.yaml (have: {list(models)})"
        )
    return models[name]


_DTYPE_MAP = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}


def precision_to_torch_dtype(precision: str) -> str:
    if precision not in _DTYPE_MAP:
        raise ValueError(
            f"precision must be one of {list(_DTYPE_MAP)}, got {precision!r}"
        )
    return _DTYPE_MAP[precision]
