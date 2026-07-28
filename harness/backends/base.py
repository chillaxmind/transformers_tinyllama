"""Backend Protocol — the seam that keeps the harness backend-agnostic.

The comparison layer only ever sees GenerationResult and intermediate tensors.
Two implementations: HFBackend (in-process Python) and TRTCppBackend
(subprocess). See determinism-harness spec, "Backend Protocol" requirement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass
class GenerationResult:
    token_ids: list[int]
    text: str
    n_prompt_tokens: int


@dataclass
class IntermediateResult:
    """Per-layer intermediate tensors for the graph-correctness preflight and
    the per-layer drift map (Matrix B)."""

    layers: dict[str, list[float]] = field(default_factory=dict)


@runtime_checkable
class Backend(Protocol):
    def load(self) -> None: ...
    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int,
        batch_size: int = 1,
        pad_side: str = "left",
    ) -> GenerationResult: ...
    def tokenize(self, text: str) -> list[int]: ...
    def intermediates(self, prompt_text: str) -> IntermediateResult: ...
    def unload(self) -> None: ...
