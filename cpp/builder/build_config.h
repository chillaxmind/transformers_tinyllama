// build_config.h — build-time config loaded from a JSON file.
//
// Build axes (changing one = a different engine). The C++ builder reads these
// to decide precision and which attention implementation to bake into the
// graph. See export-pipeline spec, "Build config axes".
#pragma once

#include <string>

namespace tt {

struct BuildConfig {
    std::string precision = "fp16";      // fp16 | bf16 | fp32
    std::string attn_impl = "sdpa";      // sdpa | eager | flash (baked into graph)
    int max_batch_size = 4;
    int max_seq_len = 2048;
    int workspace_mb = 4096;
    bool debug_outputs = false;
    // Build mode: "prefill" (S=dynamic, past_len=0) or "decode" (S=1, past_len=dynamic).
    // Option B: separate prefill + decode engines with a proper KV cache.
    std::string mode = "prefill";
    // TinyLlama architecture overrides (defaults match TinyLlama-1.1B-Chat).
    int num_hidden_layers = 22;

    // Hash string identifying the engine (recorded in build.json).
    std::string hash_key() const {
        return mode + "_" + precision + "_" + attn_impl + "_mbs" + std::to_string(max_batch_size) +
               "_msl" + std::to_string(max_seq_len) + "_ws" + std::to_string(workspace_mb) +
               "_dbg" + std::to_string(int(debug_outputs));
    }
};

// Load from a JSON file with the same field names.
BuildConfig load_build_config(const std::string& path);

}  // namespace tt
