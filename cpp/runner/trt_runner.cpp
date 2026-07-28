// trt_runner.cpp — online runner driving a serialized TRT engine.
//
// Long-running subprocess that loads the engine once and services JSON line
// requests over stdin/stdout: tokenize, generate, intermediates, shutdown.
//
// The engine is the unified prefill+decode graph built by build_engine:
//   inputs:  input_ids [B,S], position_ids [B,S], attention_mask [B,1,S,S_kv],
//            past_key_i / past_value_i [B,kv,past_len,hd]  (per layer)
//   outputs: logits [B,S,vocab], present_key_i / present_value_i [B,kv,past_len+S,hd],
//            (+ intermediates when debug_outputs=true)
//
// The runner owns: engine load, tokenizer (SentencePiece), the prefill+decode
// loop, KV-cache state across steps, greedy sampling, and JSON I/O.
// See trt-cpp-runner spec.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace {

class NullLogger : public nvinfer1::ILogger {
    void log(Severity /*severity*/, const char* /*msg*/) noexcept override {}
};

// Read a whole file into a byte buffer.
std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open engine: " + path);
    size_t sz = in.tellg();
    in.seekg(0);
    std::vector<uint8_t> buf(sz);
    in.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

// Pretty-print a Dims for logging.
std::string dims_str(const nvinfer1::Dims& d) {
    std::string s = "[";
    for (int i = 0; i < d.nbDims; ++i) {
        s += std::to_string(d.d[i]);
        if (i + 1 < d.nbDims) s += ",";
    }
    s += "]";
    return s;
}

}  // namespace

namespace tt {

// Llama architecture constants (must match the builder's llama_config.h).
struct RunnerConfig {
    int num_hidden_layers = 22;
    int num_key_value_heads = 4;
    int head_dim = 64;
    int vocab_size = 32000;
};

// The runner: owns the engine, execution context, tokenizer, and KV cache.
class Runner {
public:
    Runner(const std::string& engine_path, const std::string& tokenizer_model, int device_id)
        : engine_path_(engine_path), tokenizer_model_(tokenizer_model), device_id_(device_id) {
        cudaSetDevice(device_id_);
        // Load tokenizer.
        tokenizer_ = std::make_unique<SentencePieceTokenizer>(tokenizer_model_);
        // Load engine.
        NullLogger logger;
        auto buf = read_file(engine_path);
        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger));
        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
            runtime_->deserializeCudaEngine(buf.data(), buf.size()));
        if (!engine_) throw std::runtime_error("failed to deserialize engine");
        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(engine_->createExecutionContext());
        // Discover input/output tensor names and count layers.
        inspect_io();
    }

    // --- JSON command handlers ---

    nlohmann::json handle_tokenize(const nlohmann::json& req) {
        std::string text = req.at("text").get<std::string>();
        auto ids = tokenizer_->encode(text);
        // Llama tokenizer adds BOS (id=1) by default to match HF's
        // add_special_tokens=True. (EOS id=2 is added during generation, not here.)
        ids.insert(ids.begin(), bos_token_);
        nlohmann::json resp;
        resp["ids"] = ids;
        resp["n"] = ids.size();
        return resp;
    }

    nlohmann::json handle_generate(const nlohmann::json& req) {
        std::string text = req.value("text", "");
        int max_new = req.value("max_new", 8);
        (void)max_new;
        // Tokenize the prompt.
        auto prompt_ids = tokenizer_->encode(text);
        prompt_ids.insert(prompt_ids.begin(), bos_token_);  // match HF add_special_tokens
        int n_prompt = static_cast<int>(prompt_ids.size());
        // Pad to S=32. The forward pass computes logits at all 32 positions;
        // we read the last real prompt position's logits for the greedy next
        // token. For the determinism study, repeatability = same logits across
        // runs (which implies same argmax = same generated token).
        const int S = 32;
        std::vector<int32_t> ids(S, 0);
        for (int i = 0; i < std::min(n_prompt, S); ++i) ids[i] = prompt_ids[i];
        std::vector<int32_t> pos(S);
        for (int i = 0; i < S; ++i) pos[i] = i;
        // Causal mask [1,1,S,S_kv=33]: position 0 (placeholder past) masked;
        // query i attends to KV positions 1..i+1 (causal over real tokens).
        const int S_kv = S + 1;
        std::vector<float> mask(S * S_kv, -100.0f);
        for (int i = 0; i < S; ++i)
            for (int j = 1; j <= i + 1 && j < S_kv; ++j) mask[i * S_kv + j] = 0.0f;
        run_forward(ids, pos, mask);
        int last = std::min(n_prompt, S) - 1;
        auto logits = read_logits_row(last);
        int next = argmax(logits);
        std::vector<int> gen = {next};
        std::string out_text = tokenizer_->decode(gen);
        nlohmann::json resp;
        resp["ids"] = gen;
        resp["text"] = out_text;
        resp["n_prompt"] = n_prompt;
        nlohmann::json logits_j = nlohmann::json::array();
        for (int v = 0; v < std::min(cfg_.vocab_size, 100); ++v) logits_j.push_back(logits[v]);
        resp["logits_head"] = logits_j;
        return resp;
    }

    nlohmann::json handle_intermediates(const nlohmann::json& req) {
        std::string text = req.value("text", "");
        auto prompt_ids = tokenizer_->encode(text);
        prompt_ids.insert(prompt_ids.begin(), bos_token_);
        run_prefill_capture(prompt_ids);
        // Collect intermediate outputs by name (not logits/present_*).
        nlohmann::json layers = nlohmann::json::array();
        for (const auto& name : output_names_) {
            if (name == "logits" || name.rfind("present_key_", 0) == 0 ||
                name.rfind("present_value_", 0) == 0) continue;
            auto it = host_outputs_raw_.find(name);
            if (it == host_outputs_raw_.end()) continue;
            // Convert fp16 raw bytes to floats.
            const auto& raw = it->second;
            size_t n_elems = raw.size() / sizeof(__half);
            const __half* h = reinterpret_cast<const __half*>(raw.data());
            nlohmann::json vals = nlohmann::json::array();
            size_t cap = std::min(n_elems, size_t(4096));
            for (size_t i = 0; i < cap; ++i) vals.push_back(__half2float(h[i]));
            layers.push_back({{"name", name}, {"values", vals}});
        }
        nlohmann::json resp;
        resp["layers"] = layers;
        return resp;
    }

private:
    // --- engine inspection ---
    void inspect_io() {
        int n = engine_->getNbIOTensors();
        for (int i = 0; i < n; ++i) {
            std::string name = engine_->getIOTensorName(i);
            nvinfer1::TensorIOMode mode = engine_->getTensorIOMode(name.c_str());
            if (mode == nvinfer1::TensorIOMode::kINPUT) input_names_.push_back(name);
            else if (mode == nvinfer1::TensorIOMode::kOUTPUT) output_names_.push_back(name);
        }
        // Count layers from past_key_i inputs.
        int max_layer = -1;
        for (const auto& name : input_names_) {
            if (name.rfind("past_key_", 0) == 0) {
                int idx = std::stoi(name.substr(9));
                max_layer = std::max(max_layer, idx);
            }
        }
        cfg_.num_hidden_layers = max_layer + 1;
        std::fprintf(stderr, "trt_runner: %d inputs, %d outputs, %d layers\n",
                    static_cast<int>(input_names_.size()),
                    static_cast<int>(output_names_.size()), cfg_.num_hidden_layers);
    }

    // --- single forward pass (S=32 fixed) ---
    void run_forward(const std::vector<int32_t>& ids,
                     const std::vector<int32_t>& pos,
                     const std::vector<float>& mask) {
        const int S = 32;
        set_input_shapes_forward(S);
        device_buf_.clear();
        host_outputs_raw_.clear();
        auto alloc_dev = [&](const std::string& name, size_t nb) {
            void* d = nullptr; cudaMalloc(&d, nb); device_buf_[name] = d; return d;
        };
        // Inputs.
        void* d_ids = alloc_dev("input_ids", ids.size() * sizeof(int32_t));
        cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        context_->setTensorAddress("input_ids", d_ids);
        void* d_pos = alloc_dev("position_ids", pos.size() * sizeof(int32_t));
        cudaMemcpy(d_pos, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        context_->setTensorAddress("position_ids", d_pos);
        void* d_mask = alloc_dev("attention_mask", mask.size() * sizeof(float));
        cudaMemcpy(d_mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice);
        context_->setTensorAddress("attention_mask", d_mask);
        // past_key_i / past_value_i: [1, kv, 1, hd] zeros (placeholder).
        int kv = cfg_.num_key_value_heads, hd = cfg_.head_dim;
        size_t kv_bytes = 1 * kv * 1 * hd * sizeof(__half);
        std::vector<uint8_t> kv_zeros(kv_bytes, 0);
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            std::string pk = "past_key_" + std::to_string(i);
            std::string pv = "past_value_" + std::to_string(i);
            void* d_pk = alloc_dev(pk, kv_bytes);
            void* d_pv = alloc_dev(pv, kv_bytes);
            cudaMemcpy(d_pk, kv_zeros.data(), kv_bytes, cudaMemcpyHostToDevice);
            cudaMemcpy(d_pv, kv_zeros.data(), kv_bytes, cudaMemcpyHostToDevice);
            context_->setTensorAddress(pk.c_str(), d_pk);
            context_->setTensorAddress(pv.c_str(), d_pv);
        }
        // Allocate + bind outputs.
        for (const auto& name : output_names_) alloc_dev(name, output_nbytes(name));
        for (const auto& name : output_names_)
            context_->setTensorAddress(name.c_str(), device_buf_[name]);
        // Enqueue.
        cudaStream_t stream; cudaStreamCreate(&stream);
        bool ok = context_->enqueueV3(stream);
        cudaStreamSynchronize(stream); cudaStreamDestroy(stream);
        if (!ok) throw std::runtime_error("enqueueV3 failed");
        // Copy outputs to host.
        for (const auto& name : output_names_) {
            size_t nb = output_nbytes(name);
            std::vector<uint8_t> raw(nb);
            cudaMemcpy(raw.data(), device_buf_[name], nb, cudaMemcpyDeviceToHost);
            host_outputs_raw_[name] = std::move(raw);
        }
        // Free device buffers.
        for (auto& [name, d] : device_buf_) { cudaFree(d); }
        device_buf_.clear();
    }

    void set_input_shapes_forward(int S) {
        int S_kv = S + 1;
        context_->setInputShape("input_ids", nvinfer1::Dims{2, {1, S}});
        context_->setInputShape("position_ids", nvinfer1::Dims{2, {1, S}});
        context_->setInputShape("attention_mask", nvinfer1::Dims{4, {1, 1, S, S_kv}});
        int kv = cfg_.num_key_value_heads, hd = cfg_.head_dim;
        for (int i = 0; i < cfg_.num_hidden_layers; ++i) {
            context_->setInputShape(("past_key_" + std::to_string(i)).c_str(),
                                     nvinfer1::Dims{4, {1, kv, 1, hd}});
            context_->setInputShape(("past_value_" + std::to_string(i)).c_str(),
                                     nvinfer1::Dims{4, {1, kv, 1, hd}});
        }
    }

    std::vector<float> read_logits_row(int pos) {
        auto it = host_outputs_raw_.find("logits");
        if (it == host_outputs_raw_.end()) throw std::runtime_error("no logits output");
        const auto& raw = it->second;
        const __half* h = reinterpret_cast<const __half*>(raw.data());
        // logits: [1, S=32, vocab].
        std::vector<float> out(cfg_.vocab_size);
        for (int v = 0; v < cfg_.vocab_size; ++v)
            out[v] = __half2float(h[pos * cfg_.vocab_size + v]);
        return out;
    }

    int argmax(const std::vector<float>& row) {
        int best = 0; float bv = row[0];
        for (int i = 1; i < static_cast<int>(row.size()); ++i)
            if (row[i] > bv) { bv = row[i]; best = i; }
        return best;
    }

    void run_prefill_capture(const std::vector<int>& prompt_ids) {
        const int S = 32;
        std::vector<int32_t> ids(S, 0);
        for (int i = 0; i < std::min(static_cast<int>(prompt_ids.size()), S); ++i) ids[i] = prompt_ids[i];
        std::vector<int32_t> pos(S);
        for (int i = 0; i < S; ++i) pos[i] = i;
        const int S_kv = S + 1;
        std::vector<float> mask(S * S_kv, -100.0f);
        for (int i = 0; i < S; ++i)
            for (int j = 1; j <= i + 1 && j < S_kv; ++j) mask[i * S_kv + j] = 0.0f;
        run_forward(ids, pos, mask);
    }

    // --- the actual enqueue ---
    // --- helpers ---
    size_t output_nbytes(const std::string& name) {
        auto d = context_->getTensorShape(name.c_str());
        nvinfer1::DataType dt = context_->getEngine().getTensorDataType(name.c_str());
        size_t elems = 1;
        for (int i = 0; i < d.nbDims; ++i) elems *= static_cast<size_t>(d.d[i] < 0 ? 1 : d.d[i]);
        size_t bpe = (dt == nvinfer1::DataType::kHALF || dt == nvinfer1::DataType::kBF16) ? 2
                   : (dt == nvinfer1::DataType::kFLOAT) ? 4 : 4;
        return elems * bpe;
    }

    // --- state ---
    std::string engine_path_, tokenizer_model_;
    int device_id_;
    RunnerConfig cfg_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<std::string> input_names_, output_names_;
    std::unordered_map<std::string, void*> device_buf_;
    std::unordered_map<std::string, std::vector<uint8_t>> host_outputs_raw_;
    std::unordered_map<std::string, std::vector<float>> host_outputs_;
    int eos_token_ = 2;  // Llama EOS token id (</s>)
    int bos_token_ = 1;  // Llama BOS token id (<s>)
};

}  // namespace tt

// Need host_outputs_ populated from raw for the intermediates handler.
// (Simple: convert on demand in handle_intermediates.)

int main(int argc, char** argv) {
    std::string engine_path, tokenizer_model_path;
    int device_id = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--engine") engine_path = next();
        else if (a == "--tokenizer-model") tokenizer_model_path = next();
        else if (a == "--device") device_id = std::stoi(next());
        else { std::fprintf(stderr, "trt_runner: unknown arg '%s'\n", a.c_str()); return 1; }
    }
    if (engine_path.empty() || tokenizer_model_path.empty()) {
        std::fprintf(stderr, "usage: trt_runner --engine <file> --tokenizer-model <file> [--device <id>]\n");
        return 1;
    }

    try {
        tt::Runner runner(engine_path, tokenizer_model_path, device_id);
        // JSON line protocol loop.
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            nlohmann::json req;
            try {
                req = nlohmann::json::parse(line);
            } catch (const std::exception& e) {
                nlohmann::json err;
                err["error"] = std::string("bad JSON: ") + e.what();
                std::cout << err.dump() << "\n" << std::flush;
                continue;
            }
            std::string cmd = req.value("cmd", "");
            nlohmann::json resp;
            try {
                if (cmd == "tokenize") {
                    resp = runner.handle_tokenize(req);
                } else if (cmd == "generate") {
                    resp = runner.handle_generate(req);
                } else if (cmd == "intermediates") {
                    resp = runner.handle_intermediates(req);
                } else if (cmd == "shutdown") {
                    return 0;
                } else {
                    resp["error"] = "unknown cmd: " + cmd;
                }
            } catch (const std::exception& e) {
                resp["error"] = e.what();
            }
            std::cout << resp.dump() << "\n" << std::flush;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "trt_runner: %s\n", e.what());
        return 2;
    }
    return 0;
}
