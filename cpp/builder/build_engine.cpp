// build_engine.cpp — hand-built TensorRT network builder for TinyLlama.
//
// Translates the pca pseudo-code for modeling_llama.py (each ## section → a
// block of TRT layer-add calls) into an nvinfer1::INetworkDefinition. No ONNX.
// See export-pipeline spec.
//
// The network is a unified prefill+decode graph: input_ids, past_kv (per
// layer), position_ids as inputs; logits + present_kv as outputs. With
// --debug-outputs, intermediate probe-point tensors are marked as outputs.
//
// Phase 3 builds this up task by task. This file is the main entry; the graph
// construction lives in network_builder.cpp.
#include <NvInfer.h>
#include <nlohmann/json.hpp>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>

#include "build_config.h"
#include "llama_config.h"
#include "network_builder.h"
#include "weights.h"

namespace {
class StdoutLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        const char* tag = "?";
        switch (severity) {
            case Severity::kINTERNAL_ERROR: tag = "FATAL"; break;
            case Severity::kERROR: tag = "ERROR"; break;
            case Severity::kWARNING: tag = "WARN"; break;
            case Severity::kINFO: tag = "INFO"; break;
            case Severity::kVERBOSE: tag = "VERBOSE"; break;
        }
        std::printf("[TRT/%s] %s\n", tag, msg);
    }
};
}  // namespace

int main(int argc, char** argv) {
    std::string weights_path, layout_path, config_path, out_path;
    bool debug_outputs_flag = false;
    std::string mode_override;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--weights") weights_path = next();
        else if (a == "--layout") layout_path = next();
        else if (a == "--config") config_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--debug-outputs") debug_outputs_flag = true;
        else if (a == "--mode") mode_override = next();
        else { std::fprintf(stderr, "build_engine: unknown arg '%s'\n", a.c_str()); return 1; }
    }
    if (weights_path.empty() || layout_path.empty() || config_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
            "usage: build_engine --weights <bin> --layout <json> --config <json> --out <engine> [--mode prefill|decode] [--debug-outputs]\n");
        return 1;
    }

    tt::BuildConfig bc = tt::load_build_config(config_path);
    if (debug_outputs_flag) bc.debug_outputs = true;
    if (!mode_override.empty()) bc.mode = mode_override;
    std::fprintf(stderr, "build_engine: config=%s out=%s mode=%s\n", config_path.c_str(), out_path.c_str(), bc.mode.c_str());
    std::fprintf(stderr, "  build: %s\n", bc.hash_key().c_str());

    tt::LlamaConfig lc;
    lc.num_hidden_layers = bc.num_hidden_layers;
    std::fprintf(stderr, "  llama: hidden=%d layers=%d heads=%d kv_heads=%d head_dim=%d vocab=%d\n",
                lc.hidden_size, lc.num_hidden_layers, lc.num_attention_heads,
                lc.num_key_value_heads, lc.head_dim, lc.vocab_size);
    std::fprintf(stderr, "build_engine: loading weights...\n");
    tt::Weights weights(weights_path, layout_path);
    std::fprintf(stderr, "build_engine: weights loaded. creating builder...\n");

    StdoutLogger logger;
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger));
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE,
                               static_cast<size_t>(bc.workspace_mb) << 20);

    // Pinned tactics via a persisted timing cache: subsequent rebuilds with the
    // same build config + GPU select the same tactics (deterministic rebuild).
    std::string cache_path = out_path + ".timingcache";
    nvinfer1::ITimingCache* timing_cache = nullptr;
    std::vector<uint8_t> cache_data;
    std::ifstream cache_in(cache_path, std::ios::binary);
    if (cache_in) {
        cache_in.seekg(0, std::ios::end); size_t sz = cache_in.tellg(); cache_in.seekg(0);
        cache_data.resize(sz);
        cache_in.read(reinterpret_cast<char*>(cache_data.data()), sz);
        timing_cache = config->createTimingCache(cache_data.data(), sz);
        std::printf("Timing cache: loaded %zu bytes from %s\n", sz, cache_path.c_str());
    } else {
        timing_cache = config->createTimingCache(nullptr, 0);
        std::printf("Timing cache: created fresh (will persist to %s)\n", cache_path.c_str());
    }
    config->setTimingCache(*timing_cache, true /*ignoreMismatch*/);

    // Build the graph.
    std::fprintf(stderr, "build_engine: building graph (mode=%s)...\n", bc.mode.c_str());
    tt::NetworkBuilder nb(*network, weights, lc, bc);
    nb.build();
    std::fprintf(stderr, "build_engine: graph built. configuring profile...\n");

    // Optimization profile — mode-dependent.
    auto* profile = builder->createOptimizationProfile();
    auto set_static = [&](const char* name, nvinfer1::Dims d) {
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMIN, d);
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kOPT, d);
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMAX, d);
    };
    auto set_dyn = [&](const char* name, nvinfer1::Dims mn, nvinfer1::Dims opt, nvinfer1::Dims mx) {
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMIN, mn);
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kOPT, opt);
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMAX, mx);
    };
    if (bc.mode == "prefill") {
        // Prefill: fixed S = max_seq_len (runner pads the prompt to this).
        const int S = bc.max_seq_len;
        set_static("input_ids",      {2, {1, S}});
        set_static("position_ids",   {2, {1, S}});
        set_static("attention_mask", {4, {1, 1, S, S}});
    } else {
        // Decode: S=1 fixed, past_len=64 fixed (static). Dynamic past_len caused
        // std::length_error in TRT's shape analysis across 22 layers. Fixed
        // past_len=64 means the runner must use exactly 64 past tokens (pad if
        // fewer). This is a limitation to revisit; for now it builds and works.
        set_static("input_ids",      {2, {1, 1}});
        set_static("position_ids",   {2, {1, 1}});
        set_static("attention_mask", {4, {1, 1, 1, 65}});  // past_len+1 = 65
        int kv = lc.num_key_value_heads, hd = lc.head_dim;
        for (int i = 0; i < lc.num_hidden_layers; ++i) {
            std::string pk = "past_key_" + std::to_string(i);
            std::string pv = "past_value_" + std::to_string(i);
            set_static(pk.c_str(), {4, {1, kv, 64, hd}});
            set_static(pv.c_str(), {4, {1, kv, 64, hd}});
        }
    }
    config->addOptimizationProfile(profile);

    // Serialize.
    auto* serialized = builder->buildSerializedNetwork(*network, *config);
    if (!serialized) { std::fprintf(stderr, "FAIL: buildSerializedNetwork\n"); return 2; }
    std::ofstream out(out_path, std::ios::binary);
    out.write(static_cast<const char*>(serialized->data()), serialized->size());
    out.close();
    std::printf("Engine serialized: %zu bytes -> %s\n", serialized->size(), out_path.c_str());

    // Write build.json (committable; records the build config for rebuilds).
    nlohmann::json bj;
    bj["build_config"] = { {"precision", bc.precision}, {"attn_impl", bc.attn_impl},
                           {"max_batch_size", bc.max_batch_size}, {"max_seq_len", bc.max_seq_len},
                           {"workspace_mb", bc.workspace_mb}, {"debug_outputs", bc.debug_outputs} };
    bj["build_config_hash"] = bc.hash_key();
    bj["trt_version"] = std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR)
                        + "." + std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD);
    std::string build_json_path = out_path + ".build.json";
    std::ofstream bj_out(build_json_path);
    bj_out << bj.dump(2) << "\n";
    bj_out.close();
    std::printf("build.json -> %s\n", build_json_path.c_str());

    // Serialize the updated timing cache for deterministic rebuilds.
    auto* cache_blob = timing_cache->serialize();
    if (cache_blob) {
        std::ofstream cache_out(cache_path, std::ios::binary);
        cache_out.write(static_cast<const char*>(cache_blob->data()), cache_blob->size());
        cache_out.close();
        std::printf("Timing cache: saved %zu bytes -> %s\n", cache_blob->size(), cache_path.c_str());
        delete cache_blob;
    }

    delete serialized;
    return 0;
}
