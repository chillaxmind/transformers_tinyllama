"""export.extract_weights — extract TinyLlama safetensors to a flat mmap-friendly
binary + layout.json for the C++ hand-built TRT builder.

The C++ builder mmaps weights.bin and reads layout.json to find each tensor's
shape, dtype, and byte offset. This keeps "understand HF weight naming" logic
in Python (where it's easy) and C++ dependency-light (no safetensors reader).

See export-pipeline spec, "Weight extraction to mmap-friendly binary" requirement.

Run:
    python -m export.extract_weights --model tinyllama-chat-1.1b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from harness import paths
from harness.config import get_model, precision_to_torch_dtype

# Map torch dtypes to a simple tag + bytes-per-element for the layout.
_DTYPE_INFO = {
    torch.float32: ("f32", 4),
    torch.float16: ("f16", 2),
    torch.bfloat16: ("bf16", 2),
    torch.float64: ("f64", 8),
    torch.int64: ("i64", 8),
    torch.int32: ("i32", 4),
}


def _dtype_tag(dt: torch.dtype) -> tuple[str, int]:
    info = _DTYPE_INFO.get(dt)
    if info is None:
        raise ValueError(f"unsupported dtype {dt}; add to _DTYPE_INFO")
    return info


def extract(model_name: str, precision: str) -> tuple[Path, Path]:
    model = get_model(model_name)
    out_bin = paths.ENGINES_DIR / "weights.bin"
    out_layout = paths.ENGINES_DIR / "layout.json"

    # Download/load the safetensors shards via HuggingFace.
    from transformers import AutoModelForCausalLM

    target_dtype = getattr(torch, precision_to_torch_dtype(precision))
    print(f"Loading {model.hf_id} as {precision} ...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model.hf_id,
        torch_dtype=target_dtype,
    )
    sd = hf_model.state_dict()

    paths.ensure_dirs()
    layout: list[dict] = []
    offset = 0
    try:
        with open(out_bin, "wb") as f:
            for name, tensor in sd.items():
                tensor = tensor.contiguous().cpu()
                tag, bpe = _dtype_tag(tensor.dtype)
                try:
                    numel = int(tensor.numel())
                    nbytes = numel * bpe
                except (TypeError, ValueError) as e:
                    raise RuntimeError(f"bad tensor size for {name}: {e}") from e
                # Write raw bytes.
                f.write(
                    tensor.numpy().tobytes()
                    if tensor.dtype not in (torch.bfloat16,)
                    else _to_bytes(tensor)
                )
                layout.append(
                    {
                        "name": name,
                        "shape": list(tensor.shape),
                        "dtype": tag,
                        "byte_offset": offset,
                        "numel": numel,
                        "nbytes": nbytes,
                    }
                )
                offset += nbytes
    except OSError as e:
        raise RuntimeError(f"cannot write {out_bin}: {e}") from e

    out_layout.write_text(
        json.dumps(
            {
                "model": model.name,
                "hf_id": model.hf_id,
                "precision": precision,
                "total_bytes": offset,
                "tensors": layout,
            },
            indent=2,
        )
    )
    print(f"Wrote {out_bin} ({offset} bytes) and {out_layout} ({len(layout)} tensors)")
    return out_bin, out_layout


def _to_bytes(tensor: torch.Tensor) -> bytes:
    # bfloat16 has no numpy view; cast via int16 reinterpret.
    return tensor.view(torch.int16).numpy().tobytes()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Extract TinyLlama weights to weights.bin + layout.json"
    )
    ap.add_argument("--model", default="tinyllama-chat-1.1b")
    ap.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    args = ap.parse_args()
    extract(args.model, args.precision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
