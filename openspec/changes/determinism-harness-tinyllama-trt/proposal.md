## Why

LLM inference is not automatically deterministic: GPU kernel atomics, batch-padding reductions, attention-kernel selection, and dtype rounding all introduce drift that is invisible until two runs of the "same" prompt produce different tokens. There is no harness in this project that characterizes *whether* an inference setup is repeatable, or *where* it drifts. We need one — a determinism study, not a performance benchmark — that measures TinyLlama inference across HuggingFace Transformers and a hand-built plain-TensorRT C++ backend, pinning the environment so results are reproducible.

## What Changes

- **Add a Python determinism harness** that runs N repetitions of a generation across a matrix of configs and reports (a) per-config repeatability (Matrix A: does a config agree with itself across runs?) and (b) per-layer drift vs an HF reference (Matrix B: where does each config diverge from HF, layer by layer?). Comparison is on token-id sequences.
- **Add a hand-built TensorRT export pipeline** that extracts TinyLlama weights from safetensors to a flat mmap-friendly binary + layout.json, then builds a TRT engine via the `nvinfer1::INetworkDefinition` C++ API directly (no ONNX, no parser). The builder supports a debug-build flag that marks intermediate tensors as network outputs — the core measurement apparatus for the per-layer drift map.
- **Add a C++ TRT runner** (`trt_runner`) that loads a serialized engine, tokenizes via a Tokenizer interface (SentencePiece implementation first, extensible later), drives a unified prefill+decode loop with explicit KV-cache management, implements greedy sampling, emits intermediate tensors on request, and communicates with the Python harness over JSON line protocol on stdin/stdout.
- **Add a Backend Protocol** with two implementations: `HFBackend` (in-process Python, forward hooks for intermediates) and `TRTCppBackend` (subprocess spawning `trt_runner`). The comparison layer never touches backends — it only sees `GenerationResult{token_ids, text}` and intermediate tensors.
- **Add two preflight gates** that run before any matrix execution: (1) tokenizer parity (HF ids == C++ SentencePiece ids on a calibration set, halt on mismatch); (2) graph correctness (per-layer HF vs TRT comparison gated at a tolerance, proving the hand-built graph is faithful before any determinism claim).
- **Add a pinned Docker runtime** (single image: CUDA + TensorRT + cmake + Python ML stack + both Python and C++ SentencePiece installs) with `build.sh` / `launch.sh` / `build_cpp.sh`, project + HF-cache volume mounts, and an `env.json` report artifact recording image hash + engine hash + GPU/driver/versions as the reproducibility identifier. The harness is also runnable on a host without Docker via env-var path resolution.
- **Add a model-reference config** (`configs/models.yaml`) pointing to a local clone of the HuggingFace transformers repo and its `pca/` metadata directory, so the same harness can target other architectures (beyond Llama/TinyLlama) by adding a model entry.

## Capabilities

### New Capabilities

- `determinism-harness`: The Python harness itself — config schema (build/run split + model reference), Backend Protocol, HF and TRT-Cpp adapters, two preflight gates (tokenizer parity, graph correctness), matrix executor, per-layer drift reporter (Matrix A + B), chat-template application, env.json receipt, env-overridable path resolution for host-runnability.
- `export-pipeline`: Python safetensors → `weights.bin` + `layout.json` extraction; C++ hand-built `INetworkDefinition` network builder (no ONNX); debug-build flag marking intermediate tensors as outputs; pinned tactics + timing cache; serialized `.engine` as the pinned artifact; `build.json` recording the build config for deterministic rebuilds.
- `trt-cpp-runner`: The `trt_runner` C++ binary — engine load, Tokenizer interface with SentencePiece implementation, unified prefill/decode via a single engine, explicit KV-cache loop (RoPE positions, GQA, padding masks), greedy sampler, intermediate-tensor emission, JSON line IPC.
- `runtime-environment`: Pinned single-image Docker setup (CUDA + TRT + Python ML + both SentencePiece installs), `build.sh` / `launch.sh` / `build_cpp.sh`, project + HF-cache volume layout, engines mount-only (gitignored, rebuilt from committed `build.json`), `env.json` reproducibility receipt, host-runnable path resolution.

### Modified Capabilities
<!-- None — this is a greenfield project with no existing specs. -->

## Impact

- **New code**: `cpp/` (CMakeLists, builder, runner, tokenizer), `export/` (weight extraction), `harness/` (run, config, paths, backends, preflight, reporter), `docker/` (Dockerfile, scripts), `configs/` (models.yaml, build/*.toml, matrix/*.toml).
- **New dependencies**: TensorRT 11.1.0.106, CUDA 13.3 (or 12.9), CMake ≥ 3.31, SentencePiece (C++ lib + Python package), nlohmann/json, PyTorch + HuggingFace transformers + safetensors (Python).
- **External references used at build time**: a local clone of the HuggingFace transformers repo (`~/puffer/fourth/transformers`) and its `pca/` metadata (pseudo-code, annotated source, manifest) — the pseudo-code for `modeling_llama.py` is the authoring spec the hand-built TRT network is translated from, and the manifest supplies the preflight probe-point set.
- **No existing code modified** — greenfield project (empty git repo, no commits yet).
- **Out of scope**: TensorRT-LLM (rejected — confounds determinism attribution); ONNX export path (rejected — hand-built gives per-layer drift localization and a cleaner single-variable experiment); performance benchmarking; cross-environment portability; training/fine-tuning.
