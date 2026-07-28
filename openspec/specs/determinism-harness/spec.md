## ADDED Requirements

### Requirement: Backend Protocol with two implementations

The harness SHALL define a `Backend` Protocol with operations: `load(build_config)`, `generate(prompt, runtime_config) → GenerationResult`, `tokenize(prompt) → list[int]`, `intermediates(prompt) → {layer_name: tensor}`, and `unload()`. `GenerationResult` SHALL carry `token_ids: list[int]`, `text: str`, and `n_prompt_tokens: int`. Two implementations SHALL be provided: `HFBackend` (in-process Python, forward hooks for intermediates) and `TRTCppBackend` (subprocess spawning `trt_runner`).

#### Scenario: Comparison layer is backend-agnostic

- **WHEN** the harness compares two generation results
- **THEN** it operates only on `GenerationResult` fields and intermediate tensors
- **AND** imports no backend-specific modules

#### Scenario: HFBackend captures intermediates via forward hooks

- **WHEN** `HFBackend.intermediates(prompt)` is called
- **THEN** it runs a forward pass with hooks registered at the probe-point layers derived from the pca manifest
- **AND** returns a `{layer_name: tensor}` mapping

#### Scenario: TRTCppBackend drives the runner subprocess

- **WHEN** `TRTCppBackend` is constructed with a build config
- **THEN** it spawns `trt_runner` once (long-running) and services requests via the JSON line protocol
- **AND** resolves the runner binary path from env vars via `harness/paths.py`

### Requirement: Build/run config split

The harness SHALL represent every run as a `Config` composed of a `build_config` (engine identity: precision, attn_impl, max_batch_size, max_seq_len, workspace_mb, debug_outputs) and a `runtime_config` (matrix row: batch_size, pad_side, decoding, seed, max_new_tokens, device). Changing a build axis SHALL require a different engine; changing a runtime axis SHALL NOT.

#### Scenario: Runtime axes vary against a fixed engine

- **WHEN** a matrix specifies multiple runtime configs with the same build config
- **THEN** the harness loads one engine and runs every runtime config against it

#### Scenario: Build axes require distinct engines

- **WHEN** a matrix specifies two different build configs
- **THEN** the harness loads two distinct engines and runs each build config's runtime configs against its own engine

### Requirement: Model-reference config

The harness SHALL load a project-level `configs/models.yaml` registering each model with its `hf_id`, `architecture` (dispatch key for the builder and HF module), `capabilities` (pca manifest capability names defining the probe-point set), and optional per-model overrides of `transformers_repo` and `pca_dir`. Defaults for `transformers_repo` and `pca_subdir` SHALL apply to all models unless overridden.

#### Scenario: TinyLlama is configured

- **WHEN** the harness loads `configs/models.yaml`
- **THEN** the `tinyllama-chat-1.1b` entry resolves `hf_id: TinyLlama/TinyLlama-1.1B-Chat-v1.0`, `architecture: llama`, and the `llama-*` capabilities

#### Scenario: Another model is added without code changes

- **WHEN** a new model entry is added to `models.yaml` with a new `architecture`
- **THEN** the harness dispatches to that architecture's builder and HF module via the architecture key, without requiring harness code changes

### Requirement: Path resolution via environment variables

The harness SHALL resolve all paths through `harness/paths.py` using env vars with cwd-fallbacks: `TRANSFORMERS_TINYLLAMA_ROOT`, `TRT_RUNNER_BIN`, `BUILD_ENGINE_BIN`, `TT_ENGINES_DIR`, `HF_HOME`, `TT_TRANSFORMERS_REPO`, `TT_PCA_DIR`. The harness SHALL NOT contain `if in_docker:` branches or hardcode container paths. Docker `launch.sh` sets the env vars; host runs rely on env vars or cwd defaults — same code path.

#### Scenario: Docker run sets paths via env

- **WHEN** the harness runs inside the container launched by `launch.sh`
- **THEN** `paths.py` reads the `-e` env vars set by `launch.sh` and resolves all locations under `/workspace/...`

#### Scenario: Host run without Docker

- **WHEN** the harness runs on a host with TRT installed and no Docker env vars set
- **THEN** `paths.py` falls back to cwd-relative defaults and the harness runs the same way

### Requirement: Preflight gate — tokenizer parity

Before any matrix execution, the harness SHALL run a tokenizer-parity preflight: for each prompt in a calibration set, `HFBackend.tokenize(prompt)` SHALL equal `TRTCppBackend.tokenize(prompt)`. On any mismatch, the harness SHALL halt with a clear "tokenizer parity failed" error and SHALL NOT proceed to the matrix.

#### Scenario: Parity holds

- **WHEN** HF and C++ SentencePiece produce identical ids for all calibration prompts
- **THEN** the harness proceeds to the next preflight gate

#### Scenario: Parity fails and halts

- **WHEN** HF and C++ SentencePiece disagree on any calibration prompt
- **THEN** the harness halts with a "tokenizer parity failed" error identifying the mismatched prompt
- **AND** does not run the matrix

### Requirement: Preflight gate — graph correctness

Before any matrix execution (and after tokenizer parity passes), the harness SHALL run a graph-correctness preflight: for a calibration prompt, compare HF and TRT intermediate tensors per layer (max relative abs diff). The comparison SHALL gate at a tolerance (default 1e-3 relative for fp16, configurable). On any layer exceeding tolerance, the harness SHALL halt with a "graph correctness failed" error naming the layer, and SHALL NOT proceed to the matrix.

#### Scenario: Graph is faithful

- **WHEN** every layer's max relative abs diff is within tolerance
- **THEN** the harness proceeds to matrix execution

#### Scenario: Graph is wrong and halts

- **WHEN** any layer's max relative abs diff exceeds tolerance
- **THEN** the harness halts with a "graph correctness failed" error naming the layer and its diff
- **AND** does not run the matrix

### Requirement: Probe points derived from pca manifest

The set of intermediate tensors compared by both preflight gates and the drift map SHALL be derived from the pca manifest's symbol list for the model's configured capabilities (e.g. `LlamaRMSNorm.forward`, `LlamaAttention.forward`, `LlamaMLP.forward`), not hardcoded. The harness SHALL read `<PCA_DIR>/manifest.yaml` to determine probe points and their source-line anchors for HF forward hooks.

#### Scenario: Probe points match the model

- **WHEN** the harness loads the TinyLlama config with `capabilities: [llama-modeling, ...]`
- **THEN** the probe-point set is the symbol list from the manifest's `llama-modeling` capability
- **AND** HF forward hooks are registered at the source-line anchors listed in the manifest

### Requirement: Matrix A — per-config repeatability

The harness SHALL run, for each runtime config, N repetitions of the generation (N configurable, default 5) and report whether all N produce identical token-id sequences. The report SHALL flag any config as non-repeatable if any run disagrees with the others.

#### Scenario: A config is repeatable

- **WHEN** N runs of a runtime config all produce identical token ids
- **THEN** the matrix reports that config as `repeatable: true`

#### Scenario: A config is flaky

- **WHEN** N runs of a runtime config disagree on any token
- **THEN** the matrix reports that config as `repeatable: false` with the divergence point

### Requirement: Matrix B — per-layer drift vs HF reference

The harness SHALL, for each runtime config, compare TRT intermediate tensors against HF reference intermediate tensors per layer and report the max relative abs diff per layer and the first divergence point (the layer where drift first exceeds a reporting threshold). This requires the TRT engine to be a debug build (`debug_outputs: true`).

#### Scenario: Drift is localized

- **WHEN** a runtime config produces per-layer diffs
- **THEN** the report names the first layer where drift exceeds the reporting threshold
- **AND** the per-layer diff table is emitted in the report

#### Scenario: Release engine cannot produce Matrix B

- **WHEN** the loaded engine was built without `--debug-outputs`
- **THEN** Matrix B is skipped for that engine with a note that a debug build is required

### Requirement: Chat-template application in the harness

The harness SHALL apply the model's chat template (via `transformers` `apply_chat_template`) in Python before sending the rendered string to either backend. Backends SHALL receive raw text only; neither backend SHALL apply chat templates. This ensures the tokenizer-parity preflight is apples-to-apples.

#### Scenario: Both backends receive the same rendered string

- **WHEN** the harness processes a chat-formatted prompt
- **THEN** it applies the chat template once in Python
- **AND** sends the identical rendered string to HFBackend and TRTCppBackend for tokenization

### Requirement: env.json reproducibility receipt

Every harness report SHALL include an `env.json` artifact recording: the Docker image hash (when run in Docker), the engine hash, the build config hash (from `build.json`), `nvidia-smi` output (GPU model, driver, CUDA runtime), TRT version, CUDA version, Python/torch/transformers versions, both SentencePiece versions (Python and C++), the project git sha, and a timestamp. `env.json` is the reproducibility identifier for the run.

#### Scenario: Report includes env.json

- **WHEN** the harness completes a matrix run
- **THEN** the report directory contains `env.json` with all identifying fields populated

### Requirement: Report formats

The harness SHALL emit reports in both a human-readable terminal/table format and a machine-readable JSON artifact. Matrix A and Matrix B SHALL each be emitted as separate files (`matrix_a.txt`, `matrix_b.txt`, `results.json`).

#### Scenario: Terminal and JSON reports

- **WHEN** a matrix run completes
- **THEN** the report directory contains `matrix_a.txt`, `matrix_b.txt`, `results.json`, and `env.json`
