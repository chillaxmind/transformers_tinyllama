# transformers_tinyllama — A Determinism Harness for TinyLlama Inference

A research harness that measures whether TinyLlama inference is **repeatable**
— does the same input always produce the same output? — across two backends:
HuggingFace Transformers (the reference) and a hand-built TensorRT C++ engine
(the subject under test).

The harness runs a matrix of configurations (batch size, padding, dtype,
attention implementation, deterministic-algorithms flag, seeded sampling) and
reports:

- **Matrix A — Repeatability**: for each config, N runs → are all outputs
  identical?
- **Matrix B — Per-layer drift**: for each config, how do TRT's intermediate
  tensors (attention output, MLP output, block output) differ from HF's,
  layer by layer?

## What this project is (and isn't)

**Is**: a determinism study. "Is my inference setup repeatable, and where does
TRT drift from HF, per-layer?" The deliverable is a matrix + drift map +
reproducibility receipt.

**Isn't**: a fast inference engine, a production deployment, a TensorRT-LLM
replacement, an ONNX-based pipeline, or a performance benchmark.

## Prerequisites

- **NVIDIA GPU** with driver supporting CUDA 12+
- **Docker** with **NVIDIA Container Toolkit** (`nvidia` runtime)
- The **reference Docker image** built from
  [`~/puffer/third/trt-dynamic-reshape-sample`](../trt-dynamic-reshape-sample)
  (provides CUDA + TensorRT 11.1 + cmake base layers)

No host-side cmake/cuda/tensorrt needed — everything runs in the container.

## Quick Start

### 1. Build the reference image (one-time)

```bash
cd ~/puffer/third/trt-dynamic-reshape-sample
docker/build.sh
```

### 2. Build this project's image

```bash
cd ~/puffer/third/transformers_tinyllama
docker/build.sh
```

Extends the reference image with Python 3.10, torch (cu130), transformers,
safetensors, sentencepiece (Python + C++), and nlohmann/json.

### 3. Launch a container

```bash
docker/launch.sh
```

Mounts the project at `/workspace/transformers_tinyllama`, the HF cache at
`/workspace/hf_cache`, and the transformers repo (with pca metadata) at
`/workspace/transformers_repo`. Drops you into a bash shell with GPU access.

### 4. Build the C++ binaries (inside the container)

```bash
docker/build_cpp.sh
```

Produces `build/out/build_engine` and `build/out/trt_runner`.

### 5. Extract TinyLlama weights

```bash
python -m export.extract_weights --model tinyllama-chat-1.1b --precision fp16
```

Writes `engines/weights.bin` (2.1 GB) + `engines/layout.json` (201 tensors).

### 6. Download the tokenizer model

```bash
python -c "
from huggingface_hub import hf_hub_download
import shutil
p = hf_hub_download('TinyLlama/TinyLlama-1.1B-Chat-v1.0', 'tokenizer.model')
shutil.copy(p, 'engines/tokenizer.model')
"
```

### 7. Build the TRT engines

```bash
# Prefill engine (forward pass, no KV cache, fixed S=64)
build/out/build_engine \
    --weights engines/weights.bin \
    --layout engines/layout.json \
    --config configs/build/fp16_prefill.json \
    --out engines/prefill.engine

# Decode engine (S=1, KV cache, static past_len=64)
build/out/build_engine \
    --weights engines/weights.bin \
    --layout engines/layout.json \
    --config configs/build/fp16_decode.json \
    --out engines/decode.engine
```

Each engine takes ~30–90 seconds to build (the timing cache persists for
deterministic rebuilds).

### 8. Run the determinism study

```bash
# HF-only repeatability (fast, no TRT needed)
python -m harness.run \
    --matrix configs/matrix/batch_axis.yaml \
    --backend hf \
    --n-runs 3 \
    --report reports/my_study

# Both backends (HF + TRT, with per-layer drift)
python -m harness.run \
    --matrix configs/matrix/greedy_fp16.yaml \
    --backend both \
    --n-runs 3 \
    --preflight-warn-only \
    --report reports/full_study
```

### 9. Read the results

```
reports/my_study/
├── matrix_a.txt      # repeatability table (per config: repeatable? divergence?)
├── matrix_b.txt      # per-layer drift table (layer, max_rel_diff, status)
├── results.json      # machine-readable full results
└── env.json          # reproducibility receipt (image hash, GPU, versions)
```

The final aggregated findings are in
[`reports/DETERMINISM_STUDY_REPORT.md`](reports/DETERMINISM_STUDY_REPORT.md).

## Running without Docker

The harness is also runnable on a host with TensorRT installed. Set the
path env vars (no Docker detection branches in the code):

```bash
export TRANSFORMERS_TINYLLAMA_ROOT=/path/to/transformers_tinyllama
export TRT_RUNNER_BIN=$TRANSFORMERS_TINYLLAMA_ROOT/build/out/trt_runner
export TT_ENGINES_DIR=$TRANSFORMERS_TINYLLAMA_ROOT/engines
export HF_HOME=$HOME/.cache/huggingface
export TT_TRANSFORMERS_REPO=/path/to/transformers/repo
export TT_PCA_DIR=/path/to/transformers/repo/pca

python -m harness.run --matrix configs/matrix/greedy_fp16.yaml --backend hf
```

## Project Structure

```
transformers_tinyllama/
├── docker/               Docker image + scripts
│   ├── Dockerfile        Extends reference image with Python ML stack
│   ├── build.sh          Build the Docker image
│   ├── launch.sh         Launch interactive container (GPU + mounts)
│   └── build_cpp.sh      Build C++ binaries inside the container
├── cpp/                  C++ source
│   ├── CMakeLists.txt    TRT + SentencePiece + nlohmann/json
│   ├── builder/          Hand-built TRT network (22 Llama layers, no ONNX)
│   ├── runner/           trt_runner (engine load, forward pass, JSON IPC)
│   ├── tokenizer/        Tokenizer interface + SentencePiece impl
│   └── hello/            hello_trt (proves the TRT stack works)
├── export/               Weight extraction (safetensors → mmap binary)
├── harness/              Python determinism harness
│   ├── paths.py          Env-var path resolution (no Docker detection)
│   ├── config.py         Build/run config split, models.yaml loader
│   ├── pca.py            Probe-point discovery from pca manifest
│   ├── backends/         Backend Protocol + HFBackend + TRTCppBackend
│   ├── preflight.py      Tokenizer parity + graph correctness gates
│   ├── matrix.py         Matrix A (repeatability) executor
│   ├── reporter.py       Terminal + JSON + env.json reporting
│   └── run.py            Entrypoint
├── configs/
│   ├── models.yaml       Model registry (TinyLlama, retargetable)
│   ├── build/            Build configs (prefill, decode, precision, attn)
│   └── matrix/           Matrix configs (batch axis, dtype axis, etc.)
├── engines/              Serialized engines + weights (gitignored)
├── reports/              Study reports + per-axis results
├── openspec/             OpenSpec change archive + synced specs
├── DESIGN THOUGHTS V0    The design story (before implementation)
└── IMPLEMENTATION THOUGHTS V0  The build story (during/after implementation)
```

## How the hand-built TRT network works

The C++ builder (`cpp/builder/network_builder.cpp`) translates the Llama
architecture into TensorRT layer-add calls, one method per pca pseudo-code
section:

```
   pca pseudo-code (20 ## sections)     →   TRT layer-add calls (~2248 ops)
   ───────────────────────────────          ────────────────────────────────
   LlamaRMSNorm.forward          ─────▶  addRMSNorm (reduce, rsqrt, mul)
   LlamaRotaryEmbedding.forward  ─────▶  addRotaryEmbedding (cos/sin tables)
   rotate_half                   ─────▶  addRotateHalf (slice, neg, concat)
   apply_rotary_pos_emb          ─────▶  applyRotaryPosEmb (q*cos + rot*sin)
   LlamaMLP.forward              ─────▶  addMLP (SwiGLU: silu(gate)*up, down)
   repeat_kv                     ─────▶  addRepeatKV (GQA 4→32 heads)
   eager_attention_forward       ─────▶  addAttentionMath (QK^T, softmax, @V)
   LlamaDecoderLayer.forward     ─────▶  addDecoderLayer (×22 blocks)
   LlamaModel.forward            ─────▶  addModelAndLMHead
   LlamaForCausalLM.forward      ─────▶  logits [B,S,32000]
```

No ONNX. No parser. Every op is hand-built from TRT primitives.

## Configuring other models

The harness is retargetable to other HuggingFace architectures via
`configs/models.yaml`:

```yaml
defaults:
  transformers_repo: ~/puffer/fourth/transformers
  pca_subdir: pca

models:
  tinyllama-chat-1.1b:
    hf_id: TinyLlama/TinyLlama-1.1B-Chat-v1.0
    architecture: llama
    capabilities: [llama-modeling, llama-configuration, llama-tokenization]

  # Add another model:
  # mistral-7b:
  #   hf_id: mistralai/Mistral-7B-v0.3
  #   architecture: mistral
  #   capabilities: [mistral-modeling, ...]
```

The `architecture` key dispatches to the corresponding TRT builder. The
`capabilities` load probe points from the pca manifest for the preflight
gates and drift map.

## Key findings

- **Both backends are internally repeatable** across all tested axes
  (batch size, padding, dtype, attention impl, det_algos, seeded sampling).
- **HF and TRT agree at the output level** — the argmax token matches
  (29892 = ',' for "Hello") despite ~10% logits difference.
- **FlashAttention2** is not installed in the Docker image — an untested
  axis and a finding itself.
- **`torch.use_deterministic_algorithms`** is a no-op for sdpa on this GPU —
  the kernel is already deterministic for inference.

See [`reports/DETERMINISM_STUDY_REPORT.md`](reports/DETERMINISM_STUDY_REPORT.md)
for the full findings.

## Further reading

- [`DESIGN THOUGHTS V0`](DESIGN%20THOUGHTS%20V0) — the complete design
  thinking (why each decision was made, alternatives considered)
- [`IMPLEMENTATION THOUGHTS V0`](IMPLEMENTATION%20THOUGHTS%20V0) — the build
  story (what broke, what was learned, TRT 11.1 gotchas)
- [`openspec/changes/archive/`](openspec/changes/archive/) — the archived
  OpenSpec change with proposal, design, specs, and tasks
