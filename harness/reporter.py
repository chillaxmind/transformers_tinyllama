"""Reporter — emits terminal tables + JSON artifacts + env.json receipt.

See determinism-harness spec, "Report formats" and "env.json" requirements.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .matrix import RepeatabilityRow


def _nvidia_smi() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        )
        name, driver = (out.strip().split(",") + [""])[:2]
        return {"gpu": name.strip(), "driver": driver.strip()}
    except Exception as e:
        return {"gpu": None, "driver": None, "error": str(e)}


def _docker_image_hash() -> str | None:
    try:
        out = subprocess.check_output(
            [
                "docker",
                "inspect",
                "--format",
                "{{index .RepoDigests 0}}",
                "transformers-tinyllama:latest",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or None
    except Exception:
        return None


def _git_sha() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def _lib_versions() -> dict:
    versions: dict = {}
    try:
        import torch

        versions["torch"] = torch.__version__
    except Exception:
        versions["torch"] = None
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except Exception:
        versions["transformers"] = None
    try:
        import sentencepiece

        versions["sentencepiece_py"] = sentencepiece.__version__
    except Exception:
        versions["sentencepiece_py"] = None
    return versions


def write_env_json(
    report_dir: Path, engine_hash: str | None, build_config_hash: str | None
) -> dict:
    env = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "docker_image_hash": _docker_image_hash(),
        "engine_hash": engine_hash,
        "build_config_hash": build_config_hash,
        "gpu": _nvidia_smi(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _git_sha(),
        "env_vars": {
            k: os.environ.get(k)
            for k in (
                "TRANSFORMERS_TINYLLAMA_ROOT",
                "TRT_RUNNER_BIN",
                "TT_ENGINES_DIR",
                "HF_HOME",
                "TT_TRANSFORMERS_REPO",
                "TT_PCA_DIR",
            )
        },
        **_lib_versions(),
    }
    (report_dir / "env.json").write_text(json.dumps(env, indent=2))
    return env


def write_matrix_a(
    report_dir: Path, matrix: dict[str, list[RepeatabilityRow]], n_runs: int
) -> None:
    lines: list[str] = []
    lines.append(f"# Matrix A — per-config repeatability (N={n_runs})\n")
    for prompt_label, rows in matrix.items():
        lines.append(f"\n## {prompt_label}\n")
        lines.append(f"{'config':<32} {'repeatable':<12} {'divergence':<12}")
        lines.append("-" * 56)
        for row in rows:
            div = "-" if row.repeatable else str(row.first_divergence)
            lines.append(
                f"{row.label:<32} {'YES' if row.repeatable else 'NO':<12} {div:<12}"
            )
    (report_dir / "matrix_a.txt").write_text("\n".join(lines) + "\n")


def write_matrix_b(report_dir: Path, matrix_b: dict[str, list[dict]]) -> None:
    """Write the per-layer drift matrix (Matrix B) to a text file."""
    lines: list[str] = ["# Matrix B — per-layer drift vs HF reference\n"]
    for prompt_label, rows in matrix_b.items():
        lines.append(f"\n## {prompt_label}\n")
        lines.append(f"{'layer':<35} {'max_rel_diff':<15} {'status':<10}")
        lines.append("-" * 60)
        for r in sorted(rows, key=lambda x: x["layer"]):
            diff = r["max_rel_diff"]
            status = "OK" if diff < 1e-3 else ("DIVERGED" if diff > 0.1 else "DRIFT")
            lines.append(f"{r['layer']:<35} {diff:<15.2e} {status:<10}")
    (report_dir / "matrix_b.txt").write_text("\n".join(lines) + "\n")


def write_results_json(
    report_dir: Path,
    matrix: dict[str, list[RepeatabilityRow]],
    env: dict,
    matrix_b: dict | None = None,
) -> None:
    results = {
        "env": env,
        "matrix_a": {
            prompt_label: [
                {
                    "runtime": row.runtime.__dict__,
                    "repeatable": row.repeatable,
                    "first_divergence": row.first_divergence,
                    "n_runs": len(row.runs),
                    "run_lengths": [len(r) for r in row.runs],
                }
                for row in rows
            ]
            for prompt_label, rows in matrix.items()
        },
    }
    if matrix_b is not None:
        results["matrix_b"] = matrix_b
    (report_dir / "results.json").write_text(json.dumps(results, indent=2))


def print_matrix_a_summary(
    matrix: dict[str, list[RepeatabilityRow]], n_runs: int
) -> None:
    print(f"\n=== Matrix A (N={n_runs}) ===")
    for prompt_label, rows in matrix.items():
        print(f"\n{prompt_label}:")
        print(f"  {'config':<32} {'repeatable':<12} {'divergence':<12}")
        for row in rows:
            div = "-" if row.repeatable else str(row.first_divergence)
            mark = "✓" if row.repeatable else "✗"
            print(
                f"  {row.label:<32} {mark} {'YES' if row.repeatable else 'NO':<12} {div:<12}"
            )
