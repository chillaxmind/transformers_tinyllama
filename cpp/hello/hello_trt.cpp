// hello_trt.cpp — minimal TRT binary to prove the container + GPU + TRT stack.
//
// Builds a trivial network (one constant + one identity), serializes it,
// deserializes, runs one enqueueV3, and prints success. If this runs, the
// whole Docker → GPU → TRT chain works end-to-end.
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include <string>

namespace {
class StdoutLogger : public nvinfer1::ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        const char* tag = "?";
        switch (severity) {
            case Severity::kINTERNAL_ERROR: tag = "FATAL"; break;
            case Severity::kERROR: tag = "ERROR"; break;
            case Severity::kWARNING: tag = "WARN";  break;
            case Severity::kINFO: tag = "INFO";  break;
            case Severity::kVERBOSE: tag = "VERBOSE"; break;
        }
        std::printf("[TRT/%s] %s\n", tag, msg);
    }
};
}  // namespace

int main() {
    StdoutLogger logger;

    // 1. GPU present?
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "FAIL: no CUDA device visible\n");
        return 1;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("GPU: %s (cc %d.%d, %.0f MiB)\n", prop.name, prop.major, prop.minor,
                prop.totalGlobalMem / (1024.0 * 1024.0));

    // 2. TRT version.
    std::printf("TensorRT version: %d.%d.%d.%d (build) / %d.%d.%d.%d (runtime)\n",
                NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, NV_TENSORRT_BUILD,
                NV_TENSORRT_MAJOR, NV_TENSORRT_MINOR, NV_TENSORRT_PATCH, NV_TENSORRT_BUILD);

    // 3. Build a trivial network: input (1,4) FP32 → identity → output.
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger));
    if (!builder) { std::fprintf(stderr, "FAIL: createInferBuilder\n"); return 2; }
    // TRT 11: explicit batch is the only mode; createNetworkV2(0) is correct.
    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(
        builder->createNetworkV2(0));
    if (!network) { std::fprintf(stderr, "FAIL: createNetwork\n"); return 3; }

    auto input = network->addInput("input", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {4}});
    if (!input) { std::fprintf(stderr, "FAIL: addInput\n"); return 4; }
    auto* id = network->addIdentity(*input);
    if (!id) { std::fprintf(stderr, "FAIL: addIdentity\n"); return 5; }
    id->getOutput(0)->setName("output");
    network->markOutput(*id->getOutput(0));

    // 4. Build a runtime config + serialize.
    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!config) { std::fprintf(stderr, "FAIL: createBuilderConfig\n"); return 6; }
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1u << 20);  // 1 MiB

    auto* serialized = builder->buildSerializedNetwork(*network, *config);
    if (!serialized) { std::fprintf(stderr, "FAIL: buildSerializedNetwork\n"); return 7; }
    std::printf("Engine serialized: %zu bytes\n", serialized->size());

    // 5. Deserialize and run one inference.
    auto runtime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger));
    auto engine = std::unique_ptr<nvinfer1::ICudaEngine>(
        runtime->deserializeCudaEngine(serialized->data(), serialized->size()));
    auto context = std::unique_ptr<nvinfer1::IExecutionContext>(engine->createExecutionContext());

    float h_in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float h_out[4] = {0};
    void* d_in = nullptr;
    void* d_out = nullptr;
    cudaMalloc(&d_in, sizeof(h_in));
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);

    context->setInputShape("input", nvinfer1::Dims{1, {4}});
    context->setTensorAddress("input", d_in);
    context->setTensorAddress("output", d_out);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    bool ok = context->enqueueV3(stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);

    cudaFree(d_in);
    cudaFree(d_out);
    cudaStreamDestroy(stream);

    if (!ok) { std::fprintf(stderr, "FAIL: enqueueV3\n"); return 8; }
    bool correct = (h_out[0] == 1.0f && h_out[1] == 2.0f && h_out[2] == 3.0f && h_out[3] == 4.0f);
    std::printf("Output: %.1f %.1f %.1f %.1f\n", h_out[0], h_out[1], h_out[2], h_out[3]);
    std::printf(correct ? "OK: hello_trt passed\n" : "FAIL: output mismatch\n");
    return correct ? 0 : 9;
}
