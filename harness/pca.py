"""pca metadata loading — derives the preflight probe-point set from the
model's pca/manifest.yaml. See determinism-harness spec, "Probe points derived
from pca manifest" requirement.

The manifest lists symbols (e.g. LlamaRMSNorm.forward) with their source-line
anchors. These are the intermediate-tensor probe points used by both preflight
gates and the per-layer drift map. The harness reads them rather than
hardcoding, so the probe set is always model-derived.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import yaml

from .config import ModelRef


@dataclass
class ProbePoint:
    symbol: str  # e.g. "LlamaAttention.forward"
    source_file: (
        str  # repo-relative, e.g. src/transformers/models/llama/modeling_llama.py
    )
    pseudo_anchor: str | None  # e.g. "## LlamaAttention.forward"
    marker_line: int | None  # source line of the @pca marker


def load_probe_points(model: ModelRef) -> list[ProbePoint]:
    """Read <PCA_DIR>/manifest.yaml and return the probe points for the model's
    configured capabilities. Only symbols with known pseudo anchors / marker
    lines are usable as intermediate probe points; others are skipped."""
    manifest_path = model.pca_dir / "manifest.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"pca manifest not found at {manifest_path}. "
            f"Check TT_PCA_DIR / models.yaml for model '{model.name}'."
        )
    raw = yaml.safe_load(manifest_path.read_text())
    capabilities: dict[str, Any] = raw.get("capabilities", {})
    entries: list[dict] = raw.get("entries", [])

    # Which capabilities are configured for this model?
    wanted = set(model.capabilities)
    # Map capability -> set of member file ids.
    cap_members: dict[str, list[str]] = {}
    for cap_name, cap_spec in capabilities.items():
        if cap_name in wanted:
            cap_members[cap_name] = list(cap_spec.get("members", []))

    wanted_files: set[str] = set()
    for members in cap_members.values():
        wanted_files.update(members)

    points: list[ProbePoint] = []
    for entry in entries:
        file_id = entry.get("id", "")
        if file_id not in wanted_files:
            continue
        symbols: dict = entry.get("symbols", {}) or {}
        for sym, info in symbols.items():
            anchor = info.get("pseudoAnchor")
            marker = info.get("markerLine")
            if anchor or marker:
                points.append(
                    ProbePoint(
                        symbol=sym,
                        source_file=file_id,
                        pseudo_anchor=anchor,
                        marker_line=marker,
                    )
                )
    return points


def probe_layer_names(points: list[ProbePoint]) -> list[str]:
    """The ordered list of symbol names to compare per-layer."""
    return [p.symbol for p in points]
