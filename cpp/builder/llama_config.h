// llama_config.h — Llama architecture constants for TinyLlama-1.1B-Chat.
//
// Values confirmed from engines/layout.json (q_proj 2048 -> 32 heads * 64 dim,
// k_proj 256 -> 4 KV heads * 64 dim, 22 blocks, vocab 32000).
// Overridable from a build config JSON file.
#pragma once

#include <string>

namespace tt {

struct LlamaConfig {
    int vocab_size = 32000;
    int hidden_size = 2048;
    int intermediate_size = 5632;
    int num_hidden_layers = 22;
    int num_attention_heads = 32;
    int num_key_value_heads = 4;
    int head_dim = 64;            // hidden_size / num_attention_heads
    int max_position_embeddings = 2048;
    float rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    // Derived
    int num_key_value_groups() const { return num_attention_heads / num_key_value_heads; }
    int head_dim_total() const { return num_attention_heads * head_dim; }       // 2048
    int kv_dim_total() const { return num_key_value_heads * head_dim; }         // 256
};

}  // namespace tt
