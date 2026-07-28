// tokenizer/tokenizer.h — abstract tokenizer interface for the runner.
//
// SentencePieceTokenizer is the first implementation (loads tokenizer.model).
// Future implementations (tiktoken, BPE variants) implement this interface
// without changing call sites. See trt-cpp-runner spec.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace tt {

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual std::vector<int> encode(const std::string& text) const = 0;
    virtual std::string decode(const std::vector<int>& ids) const = 0;
};

class SentencePieceTokenizer : public Tokenizer {
public:
    explicit SentencePieceTokenizer(const std::string& model_path);
    ~SentencePieceTokenizer();
    std::vector<int> encode(const std::string& text) const override;
    std::string decode(const std::vector<int>& ids) const override;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tt
