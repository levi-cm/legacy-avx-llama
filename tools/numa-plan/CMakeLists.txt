set(TARGET llama-numa-plan)

add_executable(${TARGET} numa-plan.cpp)
target_link_libraries(${TARGET} PRIVATE llama-common llama llama-numa-plan-core ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()
