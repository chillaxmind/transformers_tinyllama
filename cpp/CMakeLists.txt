cmake_minimum_required(VERSION 3.31 FATAL_ERROR)
project(transformers_tinyllama LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- TensorRT library / header locations -------------------------------------
# In the Docker container, libs are at /usr/lib/x86_64-linux-gnu and
# headers at /usr/include (installed by the reference base image).
set(TRT_LIB_DIR "/usr/lib/x86_64-linux-gnu" CACHE PATH "Directory containing libnvinfer.so")
if(NOT DEFINED TRT_INCLUDE_DIR)
    if(EXISTS "${TRT_LIB_DIR}/../include/NvInferVersion.h")
        set(TRT_INCLUDE_DIR "${TRT_LIB_DIR}/../include")
    elseif(EXISTS "/usr/include/NvInferVersion.h")
        set(TRT_INCLUDE_DIR "/usr/include")
    else()
        message(FATAL_ERROR "NvInferVersion.h not found. Set -DTRT_INCLUDE_DIR.")
    endif()
endif()
message(STATUS "TRT_LIB_DIR:     ${TRT_LIB_DIR}")
message(STATUS "TRT_INCLUDE_DIR: ${TRT_INCLUDE_DIR}")

# --- CUDA --------------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)

# --- nlohmann/json (header-only, fetched at configure time) ------------------
include(FetchContent)
set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
FetchContent_Declare(
    nlohmann_json
    PREFIX          "${CMAKE_BINARY_DIR}/third_party/nlohmann_json"
    GIT_REPOSITORY  "https://github.com/nlohmann/json.git"
    GIT_TAG         "v3.11.3"
    GIT_SHALLOW     TRUE
    EXCLUDE_FROM_ALL
)
FetchContent_MakeAvailable(nlohmann_json)

# --- SentencePiece (C++ lib for the runner's tokenizer) ----------------------
# Always build a namespaced IMPORTED target so targets can link
# SentencePiece::SentencePiece uniformly. apt install libsentencepiece-dev
# provides libsentencepiece.so and sentencepiece_processor.h.
find_library(SentencePiece_LIB sentencepiece REQUIRED)
find_path(SentencePiece_INCLUDE_DIR sentencepiece_processor.h REQUIRED)
add_library(SentencePiece::SentencePiece INTERFACE IMPORTED)
set_target_properties(SentencePiece::SentencePiece PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${SentencePiece_INCLUDE_DIR}"
    INTERFACE_LINK_LIBRARIES "${SentencePiece_LIB}"
)
message(STATUS "SentencePiece: ${SentencePiece_LIB}, ${SentencePiece_INCLUDE_DIR}")

# --- TensorRT imported targets -----------------------------------------------
find_library(LIB_NVINFER nvinfer HINTS ${TRT_LIB_DIR} REQUIRED)
add_library(trt_nvinfer SHARED IMPORTED)
set_target_properties(trt_nvinfer PROPERTIES
    IMPORTED_LOCATION ${LIB_NVINFER}
    INTERFACE_INCLUDE_DIRECTORIES ${TRT_INCLUDE_DIR}
)

# libnvonnxparsers.so (linked for parity with the reference sample; not used
# by the hand-built builder, but keeps common helpers happy if reused).
find_library(LIB_NVONNXPARSER nvonnxparser HINTS ${TRT_LIB_DIR} REQUIRED)
add_library(trt_nvonnxparser SHARED IMPORTED)
set_target_properties(trt_nvonnxparser PROPERTIES
    IMPORTED_LOCATION ${LIB_NVONNXPARSER}
    INTERFACE_INCLUDE_DIRECTORIES ${TRT_INCLUDE_DIR}
)

# --- Common compile options for our targets ----------------------------------
# All sources live under cpp/<subdir> and include each other as
# "<subdir>/<file>"; add the cpp root as an include dir for every target.
function(tt_add_executable name)
    cmake_parse_arguments(ARG "" "" "SOURCES" ${ARGN})
    add_executable(${name} ${ARG_SOURCES})
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(${name} PRIVATE trt_nvinfer CUDA::cudart nlohmann_json::nlohmann_json)
    target_compile_options(${name} PRIVATE -Wno-deprecated-declarations)
    set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/out)
endfunction()

# --- Hello-world TRT binary (proves the container + GPU + TRT stack) ---------
tt_add_executable(hello_trt SOURCES hello/hello_trt.cpp)

# --- build_engine: hand-built TRT network builder (Phase 3) ------------------
tt_add_executable(build_engine
    SOURCES
        builder/build_engine.cpp
        builder/build_config.cpp
        builder/weights.cpp
        builder/network_builder.cpp
)

# --- trt_runner: online runner driving a serialized engine (Phase 4) ---------
tt_add_executable(trt_runner
    SOURCES
        runner/trt_runner.cpp
        tokenizer/sentencepiece_tokenizer.cpp
)
target_link_libraries(trt_runner PRIVATE SentencePiece::SentencePiece)
