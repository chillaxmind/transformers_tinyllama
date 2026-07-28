// tokenizer/sentencepiece_tokenizer.cpp — SentencePiece implementation of the
// Tokenizer interface. Loads tokenizer.model via libsentencepiece-dev.
#include "tokenizer/tokenizer.h"

#include <sentencepiece_processor.h>
#include <memory>
#include <stdexcept>

namespace tt {

struct SentencePieceTokenizer::Impl {
    sentencepiece::SentencePieceProcessor sp;
};

SentencePieceTokenizer::SentencePieceTokenizer(const std::string& model_path)
    : impl_(std::make_unique<Impl>()) {
    auto status = impl_->sp.Load(model_path);
    if (!status.ok()) {
        throw std::runtime_error("SentencePiece load failed: " + status.ToString());
    }
}

SentencePieceTokenizer::~SentencePieceTokenizer() = default;

std::vector<int> SentencePieceTokenizer::encode(const std::string& text) const {
    std::vector<std::string> pieces;
    auto status = impl_->sp.Encode(text, &pieces);
    if (!status.ok()) {
        throw std::runtime_error("SentencePiece encode failed: " + status.ToString());
    }
    std::vector<int> ids(pieces.size());
    for (size_t i = 0; i < pieces.size(); ++i) {
        ids[i] = impl_->sp.PieceToId(pieces[i]);
    }
    return ids;
}

std::string SentencePieceTokenizer::decode(const std::vector<int>& ids) const {
    std::vector<std::string> pieces(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        pieces[i] = impl_->sp.IdToPiece(ids[i]);
    }
    std::string out;
    auto status = impl_->sp.Decode(pieces, &out);
    if (!status.ok()) {
        throw std::runtime_error("SentencePiece decode failed: " + status.ToString());
    }
    return out;
}

}  // namespace tt
