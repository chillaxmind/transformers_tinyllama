// trt_runner.cpp — online runner driving a serialized TRT engine.
//
// Phase 4 implementation target. Long-running subprocess that loads an engine
// once and services JSON line requests over stdin/stdout: tokenize, generate,
// intermediates, shutdown. This is a stub; fleshed out in Phase 4.
#include <cstdio>
#include <string>
#include "tokenizer/tokenizer.h"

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
    std::printf("trt_runner: stub\n");
    std::printf("  engine=%s tokenizer=%s device=%d\n",
                engine_path.c_str(), tokenizer_model_path.c_str(), device_id);
    std::printf("  (Phase 4 will implement the JSON line protocol + decode loop here)\n");
    return 0;
}
