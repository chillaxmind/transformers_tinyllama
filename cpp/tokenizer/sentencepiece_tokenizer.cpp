// tokenizer/sentencepiece_tokenizer.cpp — SentencePiece implementation of the
// Tokenizer interface. Loads tokenizer.model via libsentencepiece-dev.
#include "tokenizer/tokenizer.h"
#include <sentencepiece_processor.h>
#include <memory>
#include <stdexcept>

namespace tt {

class SentencePieceTokenizer : public Tokenizer {
public:
    explicit SentencePieceTokenizer(const std::string& model_path) {
        sp_ = std::make_unique<sentencepiece::SentencePieceProcessor>();
        auto status = sp_->Load(model_path);
        if (!status.ok()) {
            throw std::runtime_error("SentencePiece load failed: " + status.ToString());
        }
    }
    std::vector<int> encode(const std::string& text) const override {
        std::vector<std::string> pieces;
        auto status = sp_->Encode(text, &pieces);
        if (!status.ok()) {
            throw std::runtime_error("SentencePiece encode failed: " + status.ToString());
        }
        std::vector<int> ids(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i) {
            ids[i] = sp_->PieceToId(pieces[i]);
        }
        return ids;
    }
    std::string decode(const std::vector<int>& ids) const override {
        std::vector<std::string> pieces(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            pieces[i] = sp_->IdToPiece(ids[i]);
        }
        std::string out;
        auto status = sp_->Decode(pieces, &out);
        if (!status.ok()) {
            throw std::runtime_error("SentencePiece decode failed: " + status.ToString());
        }
        return out;
    }
private:
    std::unique_ptr<sentencepiece::SentencePieceProcessor> sp_;
};

}  // namespace tt
