// network_builder.h — hand-built Llama TRT graph.
//
// Each method translates one ## section of the pca pseudo-code for
// modeling_llama.py into nvinfer1::INetworkDefinition layer-add calls.
// See export-pipeline spec, "Hand-built TensorRT network".
//
// Unified prefill+decode graph:
//   inputs:  input_ids [B, S], position_ids [B, S],
//            past_key  [B, L, past_len, kv_head_dim],
//            past_value[B, L, past_len, kv_head_dim]
//   outputs: logits [B, S, vocab],
//            present_key  [B, L, past_len+S, kv_head_dim],
//            present_value[B, L, past_len+S, kv_head_dim],
//            (debug) intermediates per probe point
#pragma once

#include <NvInfer.h>
#include <string>
#include <vector>

#include "build_config.h"
#include "llama_config.h"
#include "weights.h"

namespace tt {

class NetworkBuilder {
public:
    NetworkBuilder(nvinfer1::INetworkDefinition& net, const Weights& weights,
                   const LlamaConfig& lc, const BuildConfig& bc)
        : net_(net), weights_(weights), lc_(lc), bc_(bc) {}

    // Build the full LlamaForCausalLM graph. Called once from build_engine.cpp.
    void build();
    void buildPrefill();
    void buildDecode();

private:
    // --- sub-ops (each maps to a pca pseudo-code ## section) ---
    // 4.2 embedding: embed_tokens(input_ids) -> hidden [B,S,hidden]
    nvinfer1::ITensor* addEmbedding(nvinfer1::ITensor* input_ids);
    // 4.3 LlamaRMSNorm.forward: x * rsqrt(mean(x^2)+eps) * weight
    nvinfer1::ITensor* addRMSNorm(nvinfer1::ITensor* x, const std::string& weight_name);
    // 4.4/4.5 RoPE: compute cos/sin and apply to q,k
    void addRotaryEmbedding(nvinfer1::ITensor* position_ids,
                            nvinfer1::ITensor*& cos, nvinfer1::ITensor*& sin);
    nvinfer1::ITensor* addRotateHalf(nvinfer1::ITensor* x);
    void applyRotaryPosEmb(nvinfer1::ITensor* q, nvinfer1::ITensor* k,
                           nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                           nvinfer1::ITensor*& q_out, nvinfer1::ITensor*& k_out);
    // 4.6 QKV/O projections (matmul + bias-free)
    nvinfer1::ITensor* addLinear(nvinfer1::ITensor* x, const std::string& weight_name,
                                  int out_features);
    // 4.7 repeat_kv (GQA)
    nvinfer1::ITensor* addRepeatKV(nvinfer1::ITensor* kv, int n_rep);
    nvinfer1::ITensor* addRepeatKVStatic(nvinfer1::ITensor* kv, int n_rep);
    // 4.8 eager_attention_forward (math: QK^T/scale, +mask, softmax, @V, transpose)
    nvinfer1::ITensor* addAttentionMath(nvinfer1::ITensor* q, nvinfer1::ITensor* k,
                                         nvinfer1::ITensor* v, nvinfer1::ITensor* mask);
    // 5D broadcast variant for GQA (decode with dynamic past_len):
    // q [B,kv,n_rep,S,hd], k/v [B,kv,1,S_kv,hd] -> matmul broadcasts over n_rep.
    nvinfer1::ITensor* addAttentionMathBroadcast(nvinfer1::ITensor* q, nvinfer1::ITensor* k,
                                                  nvinfer1::ITensor* v, nvinfer1::ITensor* mask);
    // 4.8 full attention (proj, reshape, rotary, repeat_kv, KV-cache, math, o_proj)
    // Takes the post-norm hidden states; produces o_proj output [B,S,hidden]
    // and the updated present_key/present_value [B,kv,past_len+S,head_dim].
    nvinfer1::ITensor* addAttention(nvinfer1::ITensor* hidden,
                                     nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                     nvinfer1::ITensor* mask, int layer_idx,
                                     nvinfer1::ITensor* past_key, nvinfer1::ITensor* past_value,
                                     nvinfer1::ITensor*& present_key, nvinfer1::ITensor*& present_value);
    // 4.9 SwiGLU MLP: down(silu(gate(x)) * up(x))
    nvinfer1::ITensor* addMLP(nvinfer1::ITensor* x, int layer_idx);
    // 4.10 one decoder block (residual + attn + residual + mlp)
    nvinfer1::ITensor* addDecoderLayer(nvinfer1::ITensor* hidden, int layer_idx,
                                        nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                        nvinfer1::ITensor* mask,
                                        nvinfer1::ITensor* past_key, nvinfer1::ITensor* past_value,
                                        nvinfer1::ITensor*& present_key, nvinfer1::ITensor*& present_value);
    // 4.11/4.12 model (22 blocks + final norm) + lm_head -> logits
    // past_keys/past_values: empty for prefill (no KV cache), per-layer inputs for decode.
    void addModelAndLMHead(nvinfer1::ITensor* input_ids, nvinfer1::ITensor* position_ids,
                            nvinfer1::ITensor* mask,
                            std::vector<nvinfer1::ITensor*> past_keys,
                            std::vector<nvinfer1::ITensor*> past_values);

    // --- helpers ---
    nvinfer1::ITensor* addConstantFromWeights(const std::string& name,
                                               nvinfer1::Dims dims,
                                               nvinfer1::DataType dtype);
    nvinfer1::ITensor* addUnary(nvinfer1::ITensor* x, nvinfer1::UnaryOperation op);
    nvinfer1::ITensor* addBinary(nvinfer1::ITensor* a, nvinfer1::ITensor* b,
                                  nvinfer1::ElementWiseOperation op);
    nvinfer1::ITensor* addReduce(nvinfer1::ITensor* x, nvinfer1::ReduceOperation op,
                                  uint32_t axes, bool keep_dims);

    nvinfer1::INetworkDefinition& net_;
    const Weights& weights_;
    const LlamaConfig& lc_;
    const BuildConfig& bc_;
    // Storage for small scalar constants (eps, scaling) so their addresses
    // stay valid for the lifetime of network construction.
    std::vector<float> scalar_pool_;
    std::vector<int64_t> lit_pool_;  // stable storage for n_rep int64 constants
    // Intermediate tensors collected during graph construction, marked as
    // network outputs when bc_.debug_outputs is true (the drift-map apparatus).
    std::vector<std::pair<std::string, nvinfer1::ITensor*>> intermediates_;
    void record_intermediate(const std::string& name, nvinfer1::ITensor* t) {
        if (bc_.debug_outputs) intermediates_.push_back({name, t});
    }
    void mark_intermediates() {
        for (auto& [name, t] : intermediates_) {
            t->setName(name.c_str());
            net_.markOutput(*t);
        }
    }
};

}  // namespace tt
