// build_engine.cpp — hand-built TensorRT network builder for TinyLlama.
//
// Phase 3 implementation target. The full builder issues ~1000 layer-add calls
// to nvinfer1::INetworkDefinition, translating the pca pseudo-code for
// modeling_llama.py (each ## section → a block of TRT ops). This is a stub
// that parses args and exits; it is fleshed out in Phase 3.
#include <NvInfer.h>
#include <cstdio>
#include <string>
#include <vector>

namespace {
class StdoutLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        std::printf("[TRT] %s\n", msg);
    }
};
}  // namespace

int main(int argc, char** argv) {
    std::string weights_path, layout_path, config_path, out_path;
    bool debug_outputs = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (a == "--weights") weights_path = next();
        else if (a == "--layout") layout_path = next();
        else if (a == "--config") config_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--debug-outputs") debug_outputs = true;
        else { std::fprintf(stderr, "build_engine: unknown arg '%s'\n", a.c_str()); return 1; }
    }
    if (weights_path.empty() || layout_path.empty() || config_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
            "usage: build_engine --weights <bin> --layout <json> --config <toml> --out <engine> [--debug-outputs]\n");
        return 1;
    }
    StdoutLogger logger;
    std::printf("build_engine: stub\n");
    std::printf("  weights=%s layout=%s config=%s out=%s debug=%d\n",
                weights_path.c_str(), layout_path.c_str(),
                config_path.c_str(), out_path.c_str(), debug_outputs);
    std::printf("  (Phase 3 will implement the hand-built Llama network here)\n");
    return 0;
}
