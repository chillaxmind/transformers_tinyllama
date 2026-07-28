"""HFBackend — in-process HuggingFace Transformers backend (the reference).

Generates via model.generate(). Captures intermediate tensors via forward hooks
registered at the layers named by the pca manifest probe points. See
determinism-harness spec, "Backend Protocol" and "Chat-template application"
requirements.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import BuildConfig, ModelRef, precision_to_torch_dtype
from ..pca import ProbePoint, load_probe_points
from .base import GenerationResult, IntermediateResult


class HFBackend:
    def __init__(self, model: ModelRef, build: BuildConfig):
        self.model_ref = model
        self.build = build
        self._model: Any = None
        self._tokenizer: Any = None
        self._hooks: list = []
        self._captured: dict[str, torch.Tensor] = {}
        self._probe_points: list[ProbePoint] = []

    def load(self) -> None:
        dtype = precision_to_torch_dtype(self.build.precision)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_ref.hf_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_ref.hf_id,
            torch_dtype=getattr(torch, dtype),
            attn_implementation=self.build.attn_impl,
        )
        self._model.eval()
        self._probe_points = load_probe_points(self.model_ref)
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward hooks on modules named by the probe-point symbols.

        Probe-point symbols look like 'LlamaAttention.forward'. We map the
        class prefix to the corresponding module instance(s) in the model and
        hook their forward to capture the output tensor."""
        self._clear_hooks()
        # Build a map of class-name -> list of modules of that type.
        by_classname: dict[str, list[torch.nn.Module]] = {}
        for mod in self._model.modules():
            cls = type(mod).__name__
            by_classname.setdefault(cls, []).append(mod)

        for pp in self._probe_points:
            cls_name = pp.symbol.split(".")[0]
            candidates = by_classname.get(cls_name, [])
            for idx, mod in enumerate(candidates):
                name = pp.symbol if len(candidates) == 1 else f"{pp.symbol}#{idx}"
                hook = mod.register_forward_hook(self._make_hook(name))
                self._hooks.append(hook)

    def _make_hook(self, name: str):
        def hook_fn(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                self._captured[name] = tensor.detach()

        return hook_fn

    def _clear_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def tokenize(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=True)

    def generate(self, prompt_text: str, max_new_tokens: int) -> GenerationResult:
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(
            self._model.device
        )
        with torch.inference_mode():
            out = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False
            )
        ids = out[0].tolist()
        n_prompt = inputs["input_ids"].shape[1]
        gen_ids = ids[n_prompt:]
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
        return GenerationResult(token_ids=gen_ids, text=text, n_prompt_tokens=n_prompt)

    def intermediates(self, prompt_text: str) -> IntermediateResult:
        self._captured.clear()
        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(
            self._model.device
        )
        with torch.inference_mode():
            self._model(**inputs)
        layers: dict[str, list[float]] = {}
        for name, tensor in self._captured.items():
            flat = tensor.flatten().float().tolist()
            # Cap to a reasonable number of values for JSON transport.
            layers[name] = flat[:4096]
        return IntermediateResult(layers=layers)

    def unload(self) -> None:
        self._clear_hooks()
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        torch.cuda.empty_cache()
