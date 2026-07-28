// build_config.cpp — load build config from JSON.
#include "build_config.h"

#include <nlohmann/json.hpp>
#include <fstream>
#include <stdexcept>

namespace tt {

BuildConfig load_build_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open build config: " + path);
    nlohmann::json j;
    in >> j;
    BuildConfig c;
    if (j.contains("mode")) c.mode = j["mode"].get<std::string>();
    if (j.contains("precision")) c.precision = j["precision"].get<std::string>();
    if (j.contains("attn_impl")) c.attn_impl = j["attn_impl"].get<std::string>();
    if (j.contains("max_batch_size")) c.max_batch_size = j["max_batch_size"].get<int>();
    if (j.contains("max_seq_len")) c.max_seq_len = j["max_seq_len"].get<int>();
    if (j.contains("workspace_mb")) c.workspace_mb = j["workspace_mb"].get<int>();
    if (j.contains("debug_outputs")) c.debug_outputs = j["debug_outputs"].get<bool>();
    if (j.contains("num_hidden_layers")) c.num_hidden_layers = j["num_hidden_layers"].get<int>();
    return c;
}

}  // namespace tt
