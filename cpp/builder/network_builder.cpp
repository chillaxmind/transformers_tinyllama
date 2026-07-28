// network_builder.cpp — hand-built Llama TRT graph.
//
// Translates the pca pseudo-code for modeling_llama.py into TRT layer-add
// calls. Filled in task by task (4.2 embedding, 4.3 RMSNorm, ...). Sub-op
// methods currently stub NotImplementedError; build() wires the input tensors
// so the skeleton compiles and the arg/mmap/serialize path is exercisable.
#include "network_builder.h"

#include <cuda_runtime.h>
#include <stdexcept>

namespace tt {

// ---- helpers ----

nvinfer1::DataType precision_to_trt(const std::string& p) {
    if (p == "fp32") return nvinfer1::DataType::kFLOAT;
    if (p == "fp16") return nvinfer1::DataType::kHALF;
    if (p == "bf16") return nvinfer1::DataType::kBF16;
    throw std::runtime_error("unknown precision: " + p);
}

nvinfer1::ITensor* NetworkBuilder::addConstantFromWeights(const std::string& name,
                                                           nvinfer1::Dims dims,
                                                           nvinfer1::DataType dtype) {
    const TensorInfo* info = nullptr;
    const void* ptr = weights_.get(name, info);
    if (!ptr || !info) throw std::runtime_error("weight not found: " + name);
    nvinfer1::Weights w{dtype, ptr, info->numel};
    auto* layer = net_.addConstant(dims, w);
    if (!layer) throw std::runtime_error("addConstant failed for " + name);
    return layer->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addUnary(nvinfer1::ITensor* x, nvinfer1::UnaryOperation op) {
    auto* l = net_.addUnary(*x, op);
    if (!l) throw std::runtime_error("addUnary failed");
    return l->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addBinary(nvinfer1::ITensor* a, nvinfer1::ITensor* b,
                                              nvinfer1::ElementWiseOperation op) {
    auto* l = net_.addElementWise(*a, *b, op);
    if (!l) throw std::runtime_error("addElementWise failed");
    return l->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addReduce(nvinfer1::ITensor* x, nvinfer1::ReduceOperation op,
                                              uint32_t axes, bool keep_dims) {
    auto* l = net_.addReduce(*x, op, axes, keep_dims);
    if (!l) throw std::runtime_error("addReduce failed");
    return l->getOutput(0);
}

// ---- sub-ops (stubs; implemented in following tasks) ----

nvinfer1::ITensor* NetworkBuilder::addEmbedding(nvinfer1::ITensor* input_ids) {
    // LlamaModel.forward step 2: inputs_embeds = self.embed_tokens(input_ids).
    // embed_tokens.weight: [vocab, hidden] -> gather along axis 0 with input_ids
    // [B, S] -> hidden [B, S, hidden].
    auto* embed = addConstantFromWeights("model.embed_tokens.weight",
                                          nvinfer1::Dims{2, {lc_.vocab_size, lc_.hidden_size}},
                                          precision_to_trt(bc_.precision));
    auto* gather = net_.addGather(*embed, *input_ids, 0);
    if (!gather) throw std::runtime_error("addGather (embedding) failed");
    return gather->getOutput(0);
}

nvinfer1::ITensor* NetworkBuilder::addRMSNorm(nvinfer1::ITensor* x, const std::string& weight_name) {
    throw std::runtime_error("addRMSNorm not yet implemented (task 4.3)");
}

void NetworkBuilder::addRotaryEmbedding(nvinfer1::ITensor* position_ids,
                                        nvinfer1::ITensor*& cos, nvinfer1::ITensor*& sin) {
    throw std::runtime_error("addRotaryEmbedding not yet implemented (task 4.4)");
}

nvinfer1::ITensor* NetworkBuilder::addRotateHalf(nvinfer1::ITensor* x) {
    throw std::runtime_error("addRotateHalf not yet implemented (task 4.5)");
}

void NetworkBuilder::applyRotaryPosEmb(nvinfer1::ITensor* q, nvinfer1::ITensor* k,
                                        nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                        nvinfer1::ITensor*& q_out, nvinfer1::ITensor*& k_out) {
    throw std::runtime_error("applyRotaryPosEmb not yet implemented (task 4.5)");
}

nvinfer1::ITensor* NetworkBuilder::addLinear(nvinfer1::ITensor* x, const std::string& weight_name,
                                              int out_features) {
    throw std::runtime_error("addLinear not yet implemented (task 4.6)");
}

nvinfer1::ITensor* NetworkBuilder::addRepeatKV(nvinfer1::ITensor* kv, int n_rep) {
    throw std::runtime_error("addRepeatKV not yet implemented (task 4.7)");
}

nvinfer1::ITensor* NetworkBuilder::addAttention(nvinfer1::ITensor* q, nvinfer1::ITensor* k,
                                                 nvinfer1::ITensor* v, nvinfer1::ITensor* cos,
                                                 nvinfer1::ITensor* sin, int layer_idx,
                                                 nvinfer1::ITensor* past_key, nvinfer1::ITensor* past_value,
                                                 nvinfer1::ITensor*& present_key,
                                                 nvinfer1::ITensor*& present_value) {
    throw std::runtime_error("addAttention not yet implemented (task 4.8)");
}

nvinfer1::ITensor* NetworkBuilder::addMLP(nvinfer1::ITensor* x) {
    throw std::runtime_error("addMLP not yet implemented (task 4.9)");
}

nvinfer1::ITensor* NetworkBuilder::addDecoderLayer(nvinfer1::ITensor* x, int layer_idx,
                                                    nvinfer1::ITensor* cos, nvinfer1::ITensor* sin,
                                                    nvinfer1::ITensor* position_ids,
                                                    nvinfer1::ITensor* past_key, nvinfer1::ITensor* past_value,
                                                    nvinfer1::ITensor*& present_key,
                                                    nvinfer1::ITensor*& present_value) {
    throw std::runtime_error("addDecoderLayer not yet implemented (task 4.10)");
}

void NetworkBuilder::addModelAndLMHead(nvinfer1::ITensor* input_ids, nvinfer1::ITensor* position_ids,
                                        std::vector<nvinfer1::ITensor*>& present_keys,
                                        std::vector<nvinfer1::ITensor*>& present_values,
                                        std::vector<nvinfer1::ITensor*>& past_keys,
                                        std::vector<nvinfer1::ITensor*>& past_values) {
    throw std::runtime_error("addModelAndLMHead not yet implemented (task 4.11/4.12)");
}

// ---- top-level build (task 4.1: wire inputs only) ----

void NetworkBuilder::build() {
    nvinfer1::DataType dt = precision_to_trt(bc_.precision);

    // input_ids: [B, S] int32. B and S are dynamic; mark min/opt/max via profile
    // in a later task. For now, use a fixed shape profile-friendly input.
    auto* input_ids = net_.addInput("input_ids", nvinfer1::DataType::kINT32,
                                     nvinfer1::Dims{2, {-1, -1}});
    auto* position_ids = net_.addInput("position_ids", nvinfer1::DataType::kINT32,
                                        nvinfer1::Dims{2, {-1, -1}});

    // past_key / past_value per layer: [B, past_len, kv_head_dim] (we reshape
    // per layer inside the graph). Declared as single combined tensors:
    // [B, L, past_len, kv_head_dim]. past_len is dynamic (0 for prefill).
    // For the skeleton, declare them so the inputs are visible; the full
    // per-layer wiring lands in 4.11.
    auto* past_key = net_.addInput("past_key", dt,
                                    nvinfer1::Dims{4, {-1, lc_.num_hidden_layers, -1, lc_.kv_dim_total()}});
    auto* past_value = net_.addInput("past_value", dt,
                                      nvinfer1::Dims{4, {-1, lc_.num_hidden_layers, -1, lc_.kv_dim_total()}});

    (void)input_ids; (void)position_ids; (void)past_key; (void)past_value;
    // Task 4.2: embedding (temporary output to verify the gather serializes).
    // Replaced by the full model+lm_head in task 4.11/4.12.
    auto* hidden = addEmbedding(input_ids);
    hidden->setName("hidden");
    net_.markOutput(*hidden);
    std::printf("NetworkBuilder.build: skeleton + embedding (hidden marked as output)\n");
}

}  // namespace tt
