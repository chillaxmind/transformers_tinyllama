// weights.h — mmap weights.bin + load layout.json.
//
// The C++ builder mmaps the flat weights.bin and reads layout.json to find
// each tensor by name (shape, dtype, byte offset). This keeps "understand HF
// weight naming" in Python; C++ just hands pointers to TRT addConstant.
// See export-pipeline spec, "Weight extraction" + "Hand-built network".
#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

namespace tt {

struct TensorInfo {
    std::string name;
    std::vector<int> shape;
    std::string dtype;       // "f16" | "f32" | "bf16" | ...
    long byte_offset = 0;
    long numel = 0;
    long nbytes = 0;
};

class Weights {
public:
    explicit Weights(const std::string& bin_path, const std::string& layout_path);
    ~Weights();

    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    // Get a pointer into the mmap for a named tensor, plus its TensorInfo.
    // Returns nullptr if the tensor is not found.
    const void* get(const std::string& name, const TensorInfo*& info) const;

    // True if a tensor exists in the layout.
    bool has(const std::string& name) const;

    const std::unordered_map<std::string, TensorInfo>& layout() const { return tensors_; }

private:
    int fd_ = -1;
    void* mapped_ = nullptr;
    long mapped_len_ = 0;
    std::unordered_map<std::string, TensorInfo> tensors_;
};

}  // namespace tt
