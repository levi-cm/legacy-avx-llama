# llama-snb-tune: topology probe + autotune microbenchmarks.
#
# Standalone tool: no ggml/llama libraries, no libnuma, no external deps.
# Sandy Bridge only: AVX1 256-bit float (vmovaps/vaddps), 128-bit integer.

set(TARGET llama-snb-tune)

add_executable(${TARGET}
    main.cpp
    bench.cpp
    barrier.cpp
    json.cpp
    platform.cpp
    tgbench.cpp
    topology.cpp
    tuning.cpp)

target_compile_features(${TARGET} PRIVATE cxx_std_17)

# Belt and braces on top of the global build flags: AVX1 on, every forbidden
# extension explicitly off (the tool is a target binary like any other).
if (MSVC)
    target_compile_options(${TARGET} PRIVATE /arch:AVX)
else()
    target_compile_options(${TARGET} PRIVATE
        -mavx -mno-avx2 -mno-fma -mno-f16c -mno-bmi -mno-bmi2 -mno-lzcnt -mno-movbe)
endif()

target_link_libraries(${TARGET} PRIVATE Threads::Threads)

if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

# Profile/fixture test: sysfs fixtures + JSON Schema validation of the output.
if (BUILD_TESTING)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        add_test(NAME snb-tune-profile
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_snb_tune.py
                --tool $<TARGET_FILE:${TARGET}>
                --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures
                --schema ${CMAKE_CURRENT_SOURCE_DIR}/profile.schema.json
                --workdir ${CMAKE_CURRENT_BINARY_DIR}/test-out)
    endif()
endif()
