// weights.cpp — mmap weights.bin + load layout.json.
#include "weights.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace tt {

Weights::Weights(const std::string& bin_path, const std::string& layout_path) {
    // Load layout.json.
    std::ifstream in(layout_path);
    if (!in) throw std::runtime_error("cannot open layout: " + layout_path);
    nlohmann::json j;
    in >> j;
    for (const auto& t : j.at("tensors")) {
        TensorInfo info;
        info.name = t.at("name").get<std::string>();
        info.dtype = t.at("dtype").get<std::string>();
        info.byte_offset = t.at("byte_offset").get<long>();
        info.numel = t.at("numel").get<long>();
        info.nbytes = t.at("nbytes").get<long>();
        for (const auto& s : t.at("shape")) info.shape.push_back(s.get<int>());
        tensors_[info.name] = info;
    }

    // mmap weights.bin read-only.
    fd_ = ::open(bin_path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("cannot open weights.bin: " + bin_path);
    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        ::close(fd_); fd_ = -1;
        throw std::runtime_error("fstat failed: " + bin_path);
    }
    mapped_len_ = st.st_size;
    if (mapped_len_ == 0) {
        ::close(fd_); fd_ = -1;
        throw std::runtime_error("weights.bin is empty: " + bin_path);
    }
    mapped_ = ::mmap(nullptr, mapped_len_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_ == MAP_FAILED) {
        mapped_ = nullptr;
        ::close(fd_); fd_ = -1;
        throw std::runtime_error("mmap failed: " + bin_path);
    }
    std::printf("Weights: mmap %ld bytes, %zu tensors\n", mapped_len_, tensors_.size());
}

Weights::~Weights() {
    if (mapped_) ::munmap(mapped_, mapped_len_);
    if (fd_ >= 0) ::close(fd_);
}

const void* Weights::get(const std::string& name, const TensorInfo*& info) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        info = nullptr;
        return nullptr;
    }
    info = &it->second;
    return static_cast<const char*>(mapped_) + info->byte_offset;
}

bool Weights::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

}  // namespace tt
