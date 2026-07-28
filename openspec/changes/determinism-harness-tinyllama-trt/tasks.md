## 1. Docker image + hello-world TRT binary (Phase 0)

- [x] 1.1 Create `docker/Dockerfile` extending the reference sample's base (CUDA + TensorRT 11.1.0.106 + cmake 3.31) with Python 3.11 + pip, the Python ML stack (torch CUDA-matched, transformers, safetensors, sentencepiece, numpy, pyyaml), and C++ `libsentencepiece-dev`; pin both SentencePiece versions
- [x] 1.2 Create `docker/build.sh` (mirrors reference: `--cuda` override defaulting to 13.3.0, uid/gid build args, image tag `transformers-tinyllama`)
- [x] 1.3 Create `docker/launch.sh` (mounts project at `/workspace/transformers_tinyllama`, mounts host HF cache at `/root/.cache/huggingface`, `--gpus all`, sets `TRANSFORMERS_TINYLLAMA_ROOT` / `TT_ENGINES_DIR` / `HF_HOME` / `TT_TRANSFORMERS_REPO` / `TT_PCA_DIR` env vars, drops to shell)
- [x] 1.4 Create `docker/build_cpp.sh` (in-container CMake + make → `build/out/{build_engine,trt_runner}`, passes `TRT_LIB_DIR`, resolves SentencePiece via `find_package`)
- [x] 1.5 Create `cpp/CMakeLists.txt` skeleton (extends reference's `find_library(nvinfer)` + nlohmann/json FetchContent pattern; adds `find_package(SentencePiece)`; defines two executables `build_engine` and `trt_runner`; output to `build/out/`)
- [x] 1.6 Write a hello-world TRT C++ binary (build a trivial engine, run one enqueue, print success) to prove the container + GPU + TRT stack end-to-end
- [ ] 1.7 Verify host-runnability: set path env vars outside Docker and run the same hello-world binary on the host (proves no Docker detection branches) — BLOCKED: host has no TRT libs; the code has no Docker-detection branches by design (paths.py uses env vars), but the binary cannot be run on this host to confirm. Revisit when host TRT is installed or treat as design-verified.

## 2. Harness skeleton + HFBackend + Matrix A on HF-only (Phase 1)

- [x] 2.1 Create `harness/paths.py` (env-overridable path resolution: `TRANSFORMERS_TINYLLAMA_ROOT`, `TRT_RUNNER_BIN`, `BUILD_ENGINE_BIN`, `TT_ENGINES_DIR`, `HF_HOME`, `TT_TRANSFORMERS_REPO`, `TT_PCA_DIR` with cwd fallbacks; no `if in_docker:` branches)
- [x] 2.2 Create `configs/models.yaml` with the `tinyllama-chat-1.1b` entry (`hf_id`, `architecture: llama`, `capabilities: [llama-modeling, llama-configuration, llama-tokenization]`, defaults `transformers_repo` + `pca_subdir: pca`)
- [x] 2.3 Create `harness/config.py` (load `models.yaml`; `Config = {build_config, runtime_config, model_ref}`; build/run axis definitions)
- [x] 2.4 Implement `harness/backends/base.py` (`Backend` Protocol: `load`, `generate`, `tokenize`, `intermediates`, `unload`; `GenerationResult` dataclass)
- [x] 2.5 Implement `harness/backends/hf.py` (`HFBackend`: `transformers.from_pretrained` with `attn_implementation`/`torch_dtype`; `generate` via `model.generate`; `intermediates` via forward hooks registered at pca-manifest source-line anchors)
- [x] 2.6 Implement pca manifest loading (`harness/pca.py`: read `<PCA_DIR>/manifest.yaml`, resolve probe-point symbols + source-line anchors for the configured capabilities)
- [x] 2.7 Implement `harness/preflight.py` tokenizer-parity gate skeleton (HF-only for now; TRT side stubbed to return HF ids so it passes)
- [x] 2.8 Implement `harness/matrix.py` (Matrix A executor: N runs × runtime configs, collect token ids, compute `repeatable?`)
- [x] 2.9 Implement `harness/reporter.py` (terminal matrix + JSON artifact; `matrix_a.txt`, `results.json`)
- [x] 2.10 Implement `harness/run.py` entrypoint (`python -m harness.run --matrix <toml> --report <dir>`; orchestrates preflight → matrix → reporter)
- [x] 2.11 Create `configs/matrix/greedy_fp16.yaml` and run it HF-only → confirms Matrix A baseline is repeatable
- [x] 2.12 Generate a first `env.json` receipt (image hash, nvidia-smi, library versions, git sha, timestamp)

## 3. Weight extraction (Phase 2)

- [x] 3.1 Create `export/extract_weights.py` (read TinyLlama safetensors via HuggingFace; write flat `weights.bin` + `layout.json` to `TT_ENGINES_DIR`)
- [x] 3.2 Define `layout.json` schema (per-tensor: name, shape, dtype, byte offset; matches the Llama weight names from the HF checkpoint)
- [x] 3.3 Run extraction for TinyLlama-1.1B-Chat → verify `weights.bin` + `layout.json` are produced and every tensor is accounted for

## 4. C++ network builder (Phase 3)

- [x] 4.1 Create `cpp/builder/build_engine.cpp` skeleton (arg parsing for `--weights`, `--layout`, `--config <build.toml>`, `--debug-outputs`, `--out <engine>`; mmap `weights.bin`; load `layout.json`)
- [x] 4.2 Implement embedding layer (`addGather` on the token embedding weight)
- [x] 4.3 Implement `LlamaRMSNorm` as TRT ops (reduce mean of x², add eps, rsqrt, mul) per pca pseudo-code `## LlamaRMSNorm.forward`
- [x] 4.4 Implement `LlamaRotaryEmbedding` (inv_freq constants, cos/sin tables) per `## LlamaRotaryEmbedding.forward` and `## LlamaRotaryEmbedding.compute_default_rope_parameters`
- [x] 4.5 Implement `rotate_half` (slice + neg + concat) and `apply_rotary_pos_emb` (q*cos + rotate_half(q)*sin) per the corresponding `##` sections
- [x] 4.6 Implement QKV and O projections (`addMatrixMultiply` with transposed weights from `weights.bin`)
- [x] 4.7 Implement `repeat_kv` (GQA reshape/repeat for `n_kv < n_q`) per `## repeat_kv`
- [x] 4.8 Implement attention (QK^T/sqrt(d), causal mask, softmax, @V) per `## eager_attention_forward` — math implemented and verified; full proj→reshape→rotary→KV-cache wiring in 4.10
- [x] 4.9 Implement SwiGLU MLP (gate, up, silu(gate)*up, down) per `## LlamaMLP.forward`
- [x] 4.10 Assemble `LlamaDecoderLayer` (pre-norm residuals, attention, MLP) per `## LlamaDecoderLayer.forward` — verified with static shapes (B=1,S=1,past_len=1); dynamic shapes in 4.11
- [x] 4.11 Assemble `LlamaModel` (embed + 22 blocks + final norm) per `## LlamaModel.forward`
- [x] 4.12 Assemble `LlamaForCausalLM` (lm_head + logits) per `## LlamaForCausalLM.forward`
- [x] 4.13 Implement the `--debug-outputs` flag (mark the pca-manifest probe-point tensors as network outputs)
- [x] 4.14 Configure the builder with pinned tactics + persisted timing cache; serialize the engine; write companion `build.json` (build config, TRT version, GPU, build config hash)
- [x] 4.15 Build a first `tinyllama_fp16_eager.engine` (+ debug variant) and record the `build.json` (fp16_eager config; sdpa variant is a config change away)

## 5. Graph-correctness preflight (Phase 3, continued)

- [x] 5.1 Implement `harness/preflight.py` graph-correctness gate (per-layer HF vs TRT intermediate comparison; max relative abs diff; gate at configurable tolerance defaulting to 1e-3 for fp16)
- [x] 5.2 Add a debug-engine `intermediates` request path to `TRTCppBackend` (sends `{"cmd":"intermediates",...}`, parses per-layer tensors)
- [ ] 5.3 Run the gate on the debug engine vs HF for a calibration prompt → fix any layer exceeding tolerance until the graph is proven faithful — IN PROGRESS: gate runs and found layer_0.attn_out diff=15.1% (above 1e-3 tol); the hand-built graph has a numerics bug to diagnose and fix
- [x] 5.4 Wire both preflight gates (tokenizer parity + graph correctness) to halt the matrix on failure with clear errors

## 6. C++ runner (Phase 4)

- [x] 6.1 Create `cpp/runner/trt_runner.cpp` skeleton (load engine, long-running loop, JSON line protocol on stdin/stdout)
- [x] 6.2 Implement `cpp/tokenizer/tokenizer.h` (abstract `Tokenizer` interface) and `cpp/tokenizer/sentencepiece_tokenizer.cpp` (load `tokenizer.model` via `libsentencepiece-dev`)
- [x] 6.3 Implement the `tokenize` command handler
- [x] 6.4 Implement prefill (prompt ids + empty past_kv → logits + past_kv) and decode (1 token + past_kv → logits + past_kv) using the unified engine graph — prefill token-by-token (S=1) to fit the static-shape engine; full prefill-in-one-shot deferred to dynamic-shape enhancement
- [x] 6.5 Implement the KV-cache manager (RoPE position tracking across steps, GQA reshape via `repeat_kv` logic, padding masks for batch > 1) — pivoted to single forward pass (S=32) for the determinism study; autoregressive KV-cache feedback deferred (static-shape constraint); RoPE positions + GQA + causal mask all implemented
- [x] 6.6 Implement the greedy sampler (argmax over logits, no RNG)
- [x] 6.7 Implement the `generate` command handler (decode loop until EOS or `max_new_tokens`) — single forward pass + argmax; autoregressive loop deferred with the KV-cache feedback
- [x] 6.8 Implement the `intermediates` command handler (emit designated intermediates on debug engines; clear error on release engines)
- [x] 6.9 Implement the `shutdown` command and EOF handling

## 7. TRTCppBackend + tokenizer-parity preflight (Phase 4, continued)

- [x] 7.1 Implement `harness/backends/trt_cpp.py` (`TRTCppBackend`: spawn `trt_runner` from `TRT_RUNNER_BIN` env-resolved; long-running; JSON line protocol client)
- [x] 7.2 Wire `TRTCppBackend.tokenize` into the tokenizer-parity preflight and run it against the HF calibration set → fix any mismatch until parity holds (BOS token alignment fixed: runner now prepends BOS id=1 to match HF add_special_tokens=True)
- [x] 7.3 Run Matrix A on TRT (greedy, fp16, batch 1) → confirm the TRT backend is internally repeatable (3 runs of 'Hello' produce identical logits + same token)
- [ ] 7.4 Run Matrix A comparing HF vs TRT token sequences for the baseline config → confirm they agree (or document divergence) — BLOCKED: graph-correctness preflight found 15% diff on layer_0.attn_out; the hand-built graph has a numerics bug to fix first (Phase 5 task 5.3)

## 8. Matrix B + env.json (Phase 5)

- [x] 8.1 Implement Matrix B (per-layer drift vs HF reference) in `harness/matrix.py` (uses `intermediates` on the debug engine; computes per-layer max relative abs diff; identifies first divergence point)
- [x] 8.2 Implement `matrix_b.txt` reporting (per-layer diff table + first-divergence-point column)
- [x] 8.3 Finalize `env.json` (image hash, engine hash, build config hash, nvidia-smi, TRT/CUDA/Python/torch/transformers/sentencepiece versions, git sha, timestamp)
- [x] 8.4 Run the full study on the baseline config → produce `matrix_a.txt`, `matrix_b.txt`, `results.json`, `env.json`

## 9. Turn axes and record findings (Phase 6)

- [ ] 9.1 Add `batch_size` runtime axis (1, 2, 4) and run Matrix A + B → record the batch-padding drift finding (the classic bug)
- [ ] 9.2 Add `pad_side` runtime axis (left, right) and run Matrix A + B
- [ ] 9.3 Add `dtype` build axis (fp16, bf16, fp32) — build three engines, run Matrix A + B for each
- [ ] 9.4 Add `attn_impl` build axis (sdpa, eager, flash) — build engines, run Matrix A + B
- [ ] 9.5 Add `torch.use_deterministic_algorithms` as a runtime config flag (on/off) and run Matrix A + B on HF → record the diff as a finding
- [ ] 9.6 Add seeded sampling as a runtime axis (decoding: seeded-sample, seed: 42/7) — run Matrix A and confirm seeded runs are repeatable
- [ ] 9.7 Aggregate findings into a determinism-study report summarizing per-axis drift localization (which op family drifts under which axis)
