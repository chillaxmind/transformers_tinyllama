## ADDED Requirements

### Requirement: Long-running subprocess binary

The runner SHALL be a standalone C++ binary (`trt_runner`) that loads a serialized engine once at startup and remains long-running, servicing multiple requests over its lifetime. The Python harness SHALL spawn it once per harness run (not per request) to amortize engine load cost.

#### Scenario: Single process services many requests

- **WHEN** the harness spawns `trt_runner` with an engine path
- **THEN** the runner loads the engine once and reads JSON requests from stdin until EOF
- **AND** emits one JSON response per request on stdout
- **AND** terminates cleanly on EOF or an explicit `{"cmd":"shutdown"}`

### Requirement: JSON line protocol over stdin/stdout

The runner SHALL communicate with the harness via newline-delimited JSON on stdin/stdout. Each request is one JSON object on one line; each response is one JSON object on one line. The protocol SHALL support at least these commands: `tokenize` (text → ids), `generate` (prompt_ids + runtime_config → token_ids + text), `intermediates` (prompt_ids → per-layer tensors), and `shutdown`.

#### Scenario: tokenize command

- **WHEN** the harness sends `{"cmd":"tokenize","text":"Hello"}`
- **THEN** the runner responds `{"ids":[...],"n":<count>}` on one line

#### Scenario: generate command

- **WHEN** the harness sends `{"cmd":"generate","prompt_ids":[...],"max_new":64,"batch":1,"decoding":"greedy"}`
- **THEN** the runner responds `{"ids":[...],"text":"...","n_prompt":<count>}` on one line

#### Scenario: intermediates command

- **WHEN** the harness sends `{"cmd":"intermediates","prompt_ids":[...]}`
- **THEN** the runner responds with `{"layers":[{"name":"LlamaRMSNorm.forward","values":[...]},...]}` on one line, provided the engine was built with `--debug-outputs`

### Requirement: Tokenizer interface with SentencePiece implementation

The runner SHALL expose a C++ `Tokenizer` abstract interface with `encode`/`decode` methods. `SentencePieceTokenizer` SHALL be the first implementation, loading the model's `tokenizer.model` file. The interface SHALL allow future implementations (tiktoken, BPE variants) without changing call sites.

#### Scenario: SentencePiece tokenization

- **WHEN** the runner loads `tokenizer.model` via SentencePiece and receives a `tokenize` command
- **THEN** it returns token ids identical to loading the same `tokenizer.model` with the Python `sentencepiece` package (parity holds — verified by the harness preflight)

#### Scenario: Interface is extensible

- **WHEN** a future tokenizer implementation is added
- **THEN** it implements the `Tokenizer` interface and is selectable via config without modifying the runner's command handlers

### Requirement: Explicit KV-cache management

The runner SHALL manage the KV cache explicitly across decode steps, including RoPE position tracking, GQA reshape (the `n_kv < n_q` case via `repeat_kv`), and padding masks for batch sizes greater than 1. The KV cache SHALL be passed as input and updated as output on each decode step through the unified engine graph.

#### Scenario: Decode loop advances positions

- **WHEN** the runner performs decode step `t` after prefill of `S` tokens
- **THEN** it passes `position_ids = S + t - 1` and the accumulated `past_kv` as inputs
- **AND** appends the new K/V to the cache for the next step

#### Scenario: GQA with fewer KV heads

- **WHEN** the model has `num_key_value_heads < num_attention_heads`
- **THEN** the runner applies the `repeat_kv` logic (replicate KV heads) equivalent to the pca pseudo-code before attention

### Requirement: Greedy sampler

The runner SHALL implement greedy decoding (argmax over logits) as the primary sampling mode. The sampler SHALL be deterministic given identical logits — no RNG involvement. Seeded stochastic sampling (temperature, top-k) is a future runtime axis, not the baseline.

#### Scenario: Greedy is deterministic

- **WHEN** the runner performs greedy decoding on identical logits across two runs
- **THEN** the selected token ids are identical

### Requirement: Intermediate tensor emission

When the loaded engine was built with `--debug-outputs`, the runner SHALL emit the designated intermediate tensors on an `intermediates` command. When the engine was built without `--debug-outputs`, the runner SHALL respond to `intermediates` with a clear error indicating the engine does not expose intermediates.

#### Scenario: Debug engine emits intermediates

- **WHEN** the runner loaded a debug engine and receives `{"cmd":"intermediates",...}`
- **THEN** it returns the per-layer intermediate tensors designated at build time

#### Scenario: Release engine rejects intermediates

- **WHEN** the runner loaded a release engine (no `--debug-outputs`) and receives `{"cmd":"intermediates",...}`
- **THEN** it responds with an error object indicating intermediates are not available on this engine

### Requirement: Runtime config axes

The runner SHALL accept runtime config axes per `generate` request: `batch_size` (1 / 2 / 4), `pad_side` (left / right), `decoding` (greedy / seeded-sample, future), `seed` (for seeded sampling), `max_new_tokens`, and `device` (GPU id). Runtime axes SHALL NOT require rebuilding the engine.

#### Scenario: Batch size is a runtime axis

- **WHEN** two `generate` requests differ only in `batch_size`
- **THEN** both are serviced by the same loaded engine without rebuild

### Requirement: Path resolution via environment variables

The runner SHALL resolve the engine path, tokenizer model path, and GPU device from its command-line arguments. The Python harness SHALL pass these paths resolved from `harness/paths.py` (env-overridable). The runner SHALL NOT hardcode container-specific paths.

#### Scenario: Runner runs inside Docker

- **WHEN** the harness spawns the runner inside the container
- **THEN** the harness passes `/workspace/...` paths resolved from env vars set by `launch.sh`

#### Scenario: Runner runs on host without Docker

- **WHEN** the harness spawns the runner on a host with TRT installed
- **THEN** the harness passes host paths resolved from env vars or cwd defaults — same runner binary, no Docker detection
