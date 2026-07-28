// tokenizer/tokenizer.h — abstract tokenizer interface for the runner.
//
// SentencePieceTokenizer is the first implementation (loads tokenizer.model).
// Future implementations (tiktoken, BPE variants) implement this interface
// without changing call sites. See trt-cpp-runner spec.
#pragma once

#include <string>
#include <vector>

namespace tt {

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual std::vector<int> encode(const std::string& text) const = 0;
    virtual std::string decode(const std::vector<int>& ids) const = 0;
};

}  // namespace tt
