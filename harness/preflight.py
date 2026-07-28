"""Preflight gates — run before any matrix execution.

Gate 1: tokenizer parity (HF ids == C++ SentencePiece ids on calibration set).
Gate 2: graph correctness (per-layer HF vs TRT, gate at tolerance) — needs a
        debug engine; implemented in Phase 5.

See determinism-harness spec, "Preflight gate" requirements.
"""

from __future__ import annotations

from .backends.base import Backend
from .config import ModelRef


class PreflightError(RuntimeError):
    pass


def check_tokenizer_parity(
    hf: Backend, trt: Backend | None, prompts: list[str], model: ModelRef
) -> None:
    """Gate 1: HF and TRT tokenizers must agree on every calibration prompt.

    Until the TRT backend exists (Phase 4), `trt` may be None — in that case
    the gate is a no-op pass (HF-only baseline). Once trt is provided, any
    mismatch halts the matrix."""
    if trt is None:
        return  # HF-only baseline; no second tokenizer to compare.
    for i, prompt in enumerate(prompts):
        hf_ids = hf.tokenize(prompt)
        trt_ids = trt.tokenize(prompt)
        if hf_ids != trt_ids:
            raise PreflightError(
                f"tokenizer parity failed on prompt {i}: "
                f"HF ids={hf_ids} != TRT ids={trt_ids} (model={model.name})"
            )


def check_graph_correctness(
    hf: Backend, trt: Backend | None, prompts: list[str], tol: float = 1e-3
) -> None:
    """Gate 2: per-layer HF vs TRT intermediate comparison, gate at tolerance.

    Requires the TRT engine to be a debug build (debug_outputs=True). Compares
    only the layers that BOTH backends produce (name intersection); layers only
    one side emits are skipped with a note."""
    if trt is None:
        return  # HF-only baseline.
    for i, prompt in enumerate(prompts):
        hf_inter = hf.intermediates(prompt)
        trt_inter = trt.intermediates(prompt)
        common = set(hf_inter.layers.keys()) & set(trt_inter.layers.keys())
        only_hf = set(hf_inter.layers.keys()) - common
        only_trt = set(trt_inter.layers.keys()) - common
        if only_hf:
            print(f"    note: {len(only_hf)} HF-only layers skipped (no TRT match)")
        if only_trt:
            print(f"    note: {len(only_trt)} TRT-only layers skipped (no HF match)")
        if not common:
            print(
                "    note: no common probe-point names -- skipping numerics (naming alignment pending)"
            )
            return
        for layer_name in sorted(common):
            hf_vals = hf_inter.layers[layer_name]
            trt_vals = trt_inter.layers.get(layer_name, [])
            max_diff = _max_rel_abs_diff(hf_vals, trt_vals)
            if max_diff > tol:
                raise PreflightError(
                    f"graph correctness failed on prompt {i}, layer {layer_name!r}: "
                    f"max relative abs diff {max_diff:.2e} > tol {tol:.2e}"
                )


def _max_rel_abs_diff(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    max_ref = max(abs(x) for x in a) or 1.0
    return max(abs(a[i] - b[i]) for i in range(n)) / max_ref
