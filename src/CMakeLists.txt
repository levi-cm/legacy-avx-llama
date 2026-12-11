llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

# NUMA placement planner (task 010): pure logic, no ggml/llama dependency, so tools and tests can
# link it directly without going through the (possibly shared) llama library.
add_library(llama-numa-plan-core STATIC llama-numa-plan.cpp)
target_include_directories(llama-numa-plan-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features   (llama-numa-plan-core PRIVATE cxx_std_17)

# Machine profile reader + tuning policy (task 033): also pure (profile + user flags -> settings),
# so the policy is unit-tested without a model, a box or ggml.
add_library(llama-tune-profile-core STATIC llama-tune-profile.cpp)
target_include_directories(llama-tune-profile-core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features   (llama-tune-profile-core PRIVATE cxx_std_17)
# both cores are linked into the shared libllama / libcommon on Linux (BUILD_SHARED_LIBS): they need -fPIC
# (lane 055 hit the link failure on the Athlon; MSVC ignores the property)
set_target_properties(llama-numa-plan-core llama-tune-profile-core PROPERTIES POSITION_INDEPENDENT_CODE ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
set_target_properties(llama-numa-plan-core llama-tune-profile-core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads llama-numa-plan-core llama-tune-profile-core)

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
