"""harness.run — entrypoint for the determinism harness.

Usage:
    python -m harness.run --matrix configs/matrix/greedy_fp16.toml --report reports/<ts>/

Orchestrates: load config → preflight gates → matrix execution → reporter.
See determinism-harness spec.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import yaml

from . import paths
from .config import BuildConfig, RuntimeConfig, get_model
from .backends.hf import HFBackend
from .matrix import run_repeatability_matrix, RepeatabilityRow
from .preflight import PreflightError, check_graph_correctness, check_tokenizer_parity
from .reporter import (
    print_matrix_a_summary,
    write_env_json,
    write_matrix_a,
    write_matrix_b,
    write_results_json,
)


def _load_matrix_file(path: Path) -> dict:
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(path.read_text())
    # TOML support via tomllib (3.11+) or tomli (3.10, must be installed).
    try:
        import tomllib
    except Exception:
        try:
            import tomli as tomllib  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "TOML matrix configs need Python 3.11+ (tomllib) or the 'tomli' package. "
                "Prefer .yaml matrix configs."
            ) from e
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise RuntimeError(f"cannot read matrix file {path}: {e}") from e


def _safe_int(d: dict, key: str, default: int) -> int:
    try:
        return int(d.get(key, default) or default)
    except (TypeError, ValueError):
        return default


def _build_matrix_from_file(raw: dict):
    build_raw = raw.get("build", {})
    build = BuildConfig(**build_raw) if build_raw else BuildConfig()
    runtimes_raw = raw.get("runtimes", [])
    runtimes = [RuntimeConfig(**rt) for rt in runtimes_raw]
    return build, runtimes, raw


def main() -> int:
    ap = argparse.ArgumentParser(description="TinyLlama determinism harness")
    ap.add_argument(
        "--matrix", required=True, help="path to a matrix config (toml/yaml)"
    )
    ap.add_argument("--report", default=None, help="report output directory")
    ap.add_argument(
        "--backend", default="hf", choices=["hf", "trt", "both"], help="backend to run"
    )
    ap.add_argument("--n-runs", type=int, default=None, help="override runs per config")
    ap.add_argument(
        "--preflight-warn-only",
        action="store_true",
        help="warn on preflight failure instead of halting (for measuring drift)",
    )
    args = ap.parse_args()

    paths.ensure_dirs()
    raw = _load_matrix_file(Path(args.matrix))
    build, runtimes, raw = _build_matrix_from_file(raw)
    n_runs = args.n_runs if args.n_runs is not None else _safe_int(raw, "n_runs", 5)
    max_new = _safe_int(raw, "max_new_tokens", 64)
    prompts: list[str] = raw.get("prompts", ["Hello, how are you today?"])
    model_name = raw.get("model", "tinyllama-chat-1.1b")
    model = get_model(model_name)

    report_dir = (
        Path(args.report)
        if args.report
        else (paths.PROJECT_ROOT / "reports" / datetime.now().strftime("%Y%m%d_%H%M%S"))
    )
    report_dir.mkdir(parents=True, exist_ok=True)

    print(f"Harness: model={model.name} backend={args.backend} n_runs={n_runs}")
    print(f"  build: {build.hash_key()}")
    print(f"  runtimes: {[r.label() for r in runtimes]}")
    print(f"  report: {report_dir}")

    # --- Backend(s) ---
    hf = HFBackend(model, build)
    hf.load()
    trt = None
    if args.backend in ("trt", "both"):
        from .backends.trt_cpp import TRTCppBackend

        engine_path = str(paths.ENGINES_DIR / "tinyllama_fp16_eager.engine")
        tok_model = str(paths.ENGINES_DIR / "tokenizer.model")
        trt = TRTCppBackend(model, build, engine_path, tok_model, device=0)
        trt.load()

    # --- Preflight gates ---
    try:
        print("Preflight 1: tokenizer parity ...")
        check_tokenizer_parity(hf, trt, prompts, model)
        print("  OK")
        print("Preflight 2: graph correctness ...")
        check_graph_correctness(hf, trt, prompts)
        print("  OK (graph correctness checked)")
    except PreflightError as e:
        print(f"  {'WARN' if args.preflight_warn_only else 'FAIL'}: {e}")
        if not args.preflight_warn_only:
            hf.unload()
            return 2
        print("  (continuing -- preflight-warn-only)")

    # --- Matrix A ---
    backend_label = args.backend.upper()
    print(
        f"\nRunning Matrix A on {backend_label} ({n_runs} runs × {len(runtimes)} configs × {len(prompts)} prompts) ..."
    )
    # Run Matrix A on the selected backend(s).
    matrix_a: dict[str, list[RepeatabilityRow]] = {}
    if args.backend in ("hf", "both"):
        matrix_a = run_repeatability_matrix(hf, runtimes, prompts, n_runs, max_new)
    if args.backend in ("trt", "both") and trt is not None:
        matrix_a_trt = run_repeatability_matrix(trt, runtimes, prompts, n_runs, max_new)
        if args.backend == "both":
            # Merge: label HF vs TRT rows.
            for k in matrix_a:
                matrix_a[k].extend(matrix_a_trt.get(k, []))
        else:
            matrix_a = matrix_a_trt

    # --- Matrix B (per-layer drift vs HF, when TRT is available) ---
    matrix_b: dict[str, list[dict]] = {}
    if trt is not None:
        print("\nRunning Matrix B (per-layer drift vs HF) ...")
        from .preflight import _max_rel_abs_diff

        for p_idx, prompt in enumerate(prompts):
            hi = hf.intermediates(prompt)
            ti = trt.intermediates(prompt)
            common = sorted(set(hi.layers) & set(ti.layers))
            rows_b = []
            for name in common:
                diff = _max_rel_abs_diff(hi.layers[name], ti.layers.get(name, []))
                rows_b.append({"layer": name, "max_rel_diff": diff})
            matrix_b[f"prompt_{p_idx}"] = rows_b
            # Print first divergence.
            for r in sorted(rows_b, key=lambda x: x["layer"]):
                if r["max_rel_diff"] > 1e-3:
                    tag = "<-- DIVERGED" if r["max_rel_diff"] > 0.1 else ""
                    print(f"  {r['layer']:30s} diff={r['max_rel_diff']:.2e} {tag}")
                    break

    # --- Report ---
    print_matrix_a_summary(matrix_a, n_runs)
    write_matrix_a(report_dir, matrix_a, n_runs)
    if matrix_b:
        write_matrix_b(report_dir, matrix_b)

    # env.json receipt
    engine_hash = None  # Phase 5: hash of the loaded .engine
    build_hash = hashlib.sha256(build.hash_key().encode()).hexdigest()[:16]
    env = write_env_json(
        report_dir, engine_hash=engine_hash, build_config_hash=build_hash
    )
    write_results_json(report_dir, matrix_a, env, matrix_b)

    if trt is not None:
        trt.unload()
    hf.unload()
    print(f"\nReport written to {report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
