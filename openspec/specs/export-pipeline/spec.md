## ADDED Requirements

### Requirement: Weight extraction to mmap-friendly binary

The export pipeline SHALL provide a Python script that reads TinyLlama (or any configured model's) safetensors checkpoints via HuggingFace and writes a flat `weights.bin` file plus a `layout.json` file. `layout.json` SHALL name every tensor with its shape, dtype, and byte offset into `weights.bin`. The C++ builder SHALL consume these two files, mmap `weights.bin`, and never parse safetensors directly.

#### Scenario: Extract weights for a configured model

- **WHEN** the user runs the extraction script with a model name from `configs/models.yaml`
- **THEN** the script reads the model's safetensors via HuggingFace and writes `weights.bin` and `layout.json` into the engines directory
- **AND** every tensor in the checkpoint appears in `layout.json` with its name, shape, dtype, and byte offset

#### Scenario: C++ builder mmaps the extracted weights

- **WHEN** the C++ builder is invoked with `--weights` and `--layout` paths
- **THEN** it mmaps `weights.bin` and reads `layout.json`
- **AND** hands tensor pointers to TRT `addConstant` layers without linking a safetensors parser

### Requirement: Hand-built TensorRT network via INetworkDefinition

The export pipeline SHALL build the TRT network by issuing `nvinfer1::INetworkDefinition` layer-add calls in C++ directly. It SHALL NOT use `torch.onnx.export`, the ONNX parser, or any ONNX intermediate. The network SHALL faithfully implement the Llama architecture as described by the pca pseudo-code for `modeling_llama.py` (each `##` section translated to a block of TRT layer-add calls), cross-checked against the annotated source for ambiguous details.

#### Scenario: Build a TinyLlama engine without ONNX

- **WHEN** the builder is invoked with a build config specifying precision and attention implementation
- **THEN** it constructs the full 22-block Llama decoder plus embedding, final norm, and lm_head via `INetworkDefinition` calls
- **AND** no ONNX file is produced or consumed at any point

#### Scenario: Each Llama sub-op is translated from pca pseudo-code

- **WHEN** implementing a Llama sub-op (RMSNorm, RoPE, rotate_half, apply_rotary_pos_emb, SwiGLU MLP, repeat_kv, attention, decoder block, model, causal LM head)
- **THEN** the implementation follows the corresponding `##` section in `pca/pseudo/src/transformers/models/llama/modeling_llama.md`
- **AND** the annotated source (`pca/annotated/.../modeling_llama.py`) is the line-level reference for ambiguous details

### Requirement: Debug-build flag marking intermediate tensors as outputs

The builder SHALL support a `--debug-outputs` build flag that marks designated intermediate tensors as network outputs. The set of intermediates to mark SHALL be derived from the pca manifest's symbol list for the model's `llama-modeling` capability (e.g. `LlamaRMSNorm.forward`, `LlamaAttention.forward`, `LlamaMLP.forward` outputs). A debug engine and a release engine (flag off) SHALL be distinct artifacts — `debug_outputs` is a build axis, not a runtime toggle.

#### Scenario: Debug build exposes intermediates

- **WHEN** the builder is invoked with `--debug-outputs`
- **THEN** the resulting engine can emit the designated intermediate tensors on request
- **AND** the engine's `build.json` records `debug_outputs: true`

#### Scenario: Release build omits intermediates

- **WHEN** the builder is invoked without `--debug-outputs`
- **THEN** the resulting engine cannot emit intermediate tensors (they are not network outputs)
- **AND** the engine's `build.json` records `debug_outputs: false`

### Requirement: Pinned tactics and timing cache

The builder SHALL pin algorithm/tactic selection by serializing the engine (tactics are frozen at build time) and SHALL persist a timing cache so subsequent rebuilds with the same build config select the same tactics. The serialized `.engine` is the pinned artifact; it SHALL NOT be rebuilt unless a build axis intentionally changes.

#### Scenario: Engine is built once and reused

- **WHEN** an engine is built for a given build config
- **THEN** the same `.engine` file is reused across all matrix runs against that build config
- **AND** the engine is not rebuilt on every harness invocation

#### Scenario: Deterministic rebuild from build config

- **WHEN** an engine is rebuilt with the same build config, same pinned image, and same GPU
- **THEN** the timing cache yields the same tactic selections
- **AND** the resulting engine is deterministic relative to the prior build

### Requirement: build.json records the build config

The builder SHALL write a `build.json` alongside every `.engine` recording the full build config (precision, attn_impl, max_batch_size, max_seq_len, workspace_mb, debug_outputs), the TRT version, the GPU model, and a hash of the build config. `build.json` SHALL be committable to git (the engine itself is not).

#### Scenario: build.json enables deterministic rebuild

- **WHEN** a `build.json` is present but the `.engine` is missing
- **THEN** the builder can reproduce the engine from `build.json` given the same pinned image and GPU

#### Scenario: build.json identifies the engine

- **WHEN** the harness loads an engine
- **THEN** it reads the companion `build.json` and records the build config hash in `env.json`

### Requirement: Unified prefill and decode graph

The builder SHALL produce a single engine graph usable for both prefill and decode, with `input_ids`, `past_kv`, and `position_ids` as inputs. Prefill passes all prompt tokens with empty `past_kv` and positions `0..S-1`; decode passes one token with `past_kv` and position `S`. The graph SHALL NOT split prefill and decode into separate engines.

#### Scenario: Prefill and decode use the same engine

- **WHEN** the runner performs prefill and then decode
- **THEN** both call into the same serialized engine with different input shapes
- **AND** no second engine is loaded

### Requirement: Build config axes

The builder SHALL accept build config axes: `precision` (fp16 / bf16 / fp32), `attn_impl` (sdpa / eager / flash, baked into the graph), `max_batch_size`, `max_seq_len`, `workspace_mb`, and `debug_outputs` (on / off). Changing any build axis SHALL produce a different engine.

#### Scenario: Precision is a build axis

- **WHEN** the builder is invoked with `precision: fp16` vs `precision: bf16`
- **THEN** two distinct engines are produced
- **AND** each engine's `build.json` records its precision
