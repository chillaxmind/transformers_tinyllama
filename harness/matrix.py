"""Matrix executor.

Matrix A: per-config repeatability — N runs of a generation under a fixed
          runtime config; repeatable? iff all N produce identical token ids.
Matrix B: per-layer drift vs HF reference — requires a debug TRT engine;
          implemented in Phase 5.

See determinism-harness spec, "Matrix A" and "Matrix B" requirements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .backends.base import Backend
from .config import RuntimeConfig


@dataclass
class RepeatabilityRow:
    runtime: RuntimeConfig
    runs: list[list[int]] = field(default_factory=list)
    repeatable: bool = True
    first_divergence: int | None = None  # token index where runs first differ

    @property
    def label(self) -> str:
        return self.runtime.label()


def run_repeatability(
    backend: Backend,
    runtime: RuntimeConfig,
    prompt: str,
    n_runs: int,
    max_new_tokens: int,
) -> RepeatabilityRow:
    row = RepeatabilityRow(runtime=runtime)
    for _ in range(n_runs):
        res = backend.generate(prompt, max_new_tokens=max_new_tokens)
        row.runs.append(res.token_ids)
    # All runs identical?
    first = row.runs[0]
    row.repeatable = all(r == first for r in row.runs)
    if not row.repeatable:
        for idx in range(min(len(r) for r in row.runs)):
            if any(r[idx] != first[idx] for r in row.runs):
                row.first_divergence = idx
                break
    return row


def run_repeatability_matrix(
    backend: Backend,
    runtimes: list[RuntimeConfig],
    prompts: list[str],
    n_runs: int,
    max_new_tokens: int,
) -> dict[str, list[RepeatabilityRow]]:
    """Returns {prompt_label: [RepeatabilityRow per runtime config]}."""
    out: dict[str, list[RepeatabilityRow]] = {}
    for p_idx, prompt in enumerate(prompts):
        rows: list[RepeatabilityRow] = []
        for rt in runtimes:
            row = run_repeatability(backend, rt, prompt, n_runs, max_new_tokens)
            rows.append(row)
        out[f"prompt_{p_idx}"] = rows
    return out
