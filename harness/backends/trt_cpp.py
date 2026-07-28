"""TRTCppBackend — subprocess backend driving the C++ trt_runner.

Spawns trt_runner once (long-running) and speaks JSON line protocol over
stdin/stdout. See trt-cpp-runner spec and determinism-harness spec.

Phase 4 fills in the real runner. This module is written now so the harness
shape is complete; the runner binary is a stub until Phase 4.
"""

from __future__ import annotations

import json
import subprocess

from ..config import BuildConfig, ModelRef
from ..paths import TRT_RUNNER
from .base import GenerationResult, IntermediateResult


class TRTCppBackend:
    def __init__(
        self,
        model: ModelRef,
        build: BuildConfig,
        engine_path: str,
        tokenizer_model_path: str,
        device: int = 0,
    ):
        self.model_ref = model
        self.build = build
        self.engine_path = engine_path
        self.tokenizer_model_path = tokenizer_model_path
        self.device = device
        self._proc: subprocess.Popen | None = None

    def load(self) -> None:
        cmd = [
            str(TRT_RUNNER),
            "--engine",
            self.engine_path,
            "--tokenizer-model",
            self.tokenizer_model_path,
            "--device",
            str(self.device),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _request(self, obj: dict) -> dict:
        assert self._proc and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(obj) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("trt_runner closed stdout unexpectedly")
        try:
            return json.loads(line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"trt_runner returned non-JSON: {line!r}") from e

    def tokenize(self, text: str) -> list[int]:
        resp = self._request({"cmd": "tokenize", "text": text})
        if "error" in resp:
            raise RuntimeError(f"trt_runner tokenize: {resp['error']}")
        return list(resp.get("ids", []))

    def generate(self, prompt_text: str, max_new_tokens: int) -> GenerationResult:
        # The runner tokenizes the prompt itself (it owns the tokenizer).
        resp = self._request(
            {
                "cmd": "generate",
                "text": prompt_text,
                "max_new": max_new_tokens,
                "decoding": "greedy",
            }
        )
        if "error" in resp:
            raise RuntimeError(f"trt_runner generate: {resp['error']}")
        try:
            n_prompt = int(resp.get("n_prompt", 0) or 0)
        except (TypeError, ValueError):
            n_prompt = 0
        return GenerationResult(
            token_ids=list(resp.get("ids", [])),
            text=resp.get("text", ""),
            n_prompt_tokens=n_prompt,
        )

    def intermediates(self, prompt_text: str) -> IntermediateResult:
        resp = self._request({"cmd": "intermediates", "text": prompt_text})
        if "error" in resp:
            raise RuntimeError(f"trt_runner intermediates: {resp['error']}")
        layers = {
            layer["name"]: list(layer["values"]) for layer in resp.get("layers", [])
        }
        return IntermediateResult(layers=layers)

    def unload(self) -> None:
        if self._proc:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None
