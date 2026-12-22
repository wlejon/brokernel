function(brokernel_add_test name)
    add_executable(${name} ${name}.cpp no_dialogs.cpp)
    target_link_libraries(${name} PRIVATE brokernel)
    if(MSVC)
        target_compile_options(${name} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME ${name} COMMAND ${name})
    # A GPU test with no Vulkan device exits 77: skipped, not passed.
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

brokernel_add_test(test_smoke)
brokernel_add_test(test_lexer_parser)
brokernel_add_test(test_sema_types)
brokernel_add_test(test_lang_types)
brokernel_add_test(test_modules_generics)
brokernel_add_test(test_spirv_stages)
target_sources(test_spirv_stages PRIVATE test_spirv_stages_compute.cpp)
# Every stage's module goes through spirv-val when the Vulkan SDK has it.
find_program(BROKERNEL_SPIRV_VAL spirv-val HINTS "$ENV{VULKAN_SDK}/bin")
target_compile_definitions(test_spirv_stages PRIVATE
    BROKERNEL_SPIRV_VAL="$<$<BOOL:${BROKERNEL_SPIRV_VAL}>:${BROKERNEL_SPIRV_VAL}>")
brokernel_add_test(test_ray_query)
target_compile_definitions(test_ray_query PRIVATE
    BROKERNEL_SPIRV_VAL="$<$<BOOL:${BROKERNEL_SPIRV_VAL}>:${BROKERNEL_SPIRV_VAL}>")
if(UNIX AND NOT APPLE)
    target_link_libraries(test_ray_query PRIVATE dl)
endif()
brokernel_add_test(test_cpu_gpu_parity)
target_sources(test_cpu_gpu_parity PRIVATE test_cpu_gpu_parity_atomics.cpp)
target_compile_definitions(test_cpu_gpu_parity PRIVATE
    BROKERNEL_SPIRV_VAL="$<$<BOOL:${BROKERNEL_SPIRV_VAL}>:${BROKERNEL_SPIRV_VAL}>")
brokernel_add_test(test_math_parity)
brokernel_add_test(test_noise_reference)
target_compile_definitions(test_noise_reference PRIVATE
    BROKERNEL_NOISE_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/noise_reference.bin")
brokernel_add_test(test_wishlist)
brokernel_add_test(test_compile_cache)
brokernel_add_test(test_struct_stores)
brokernel_add_test(test_index_bounds)
brokernel_add_test(test_df32)
target_compile_definitions(test_df32 PRIVATE
    BROKERNEL_SPIRV_VAL="$<$<BOOL:${BROKERNEL_SPIRV_VAL}>:${BROKERNEL_SPIRV_VAL}>")
brokernel_add_test(test_runtime_knobs_ad)
brokernel_add_test(test_knob_grid_opt)
brokernel_add_test(test_vjp_ad)
target_compile_definitions(test_vjp_ad PRIVATE
    BROKERNEL_SPIRV_VAL="$<$<BOOL:${BROKERNEL_SPIRV_VAL}>:${BROKERNEL_SPIRV_VAL}>")
brokernel_add_test(test_vjp_flow)
brokernel_add_test(test_ad_spirv_diff)
target_compile_definitions(test_ad_spirv_diff PRIVATE
    BROKERNEL_SPIRV_VAL="$<$<BOOL:${BROKERNEL_SPIRV_VAL}>:${BROKERNEL_SPIRV_VAL}>")
brokernel_add_test(test_fuzzy)
brokernel_add_test(test_knob_activity)
brokernel_add_test(test_verify_multitarget)
brokernel_add_test(test_formal_spirv_proof_bundle)
brokernel_add_test(test_kernel_prove)
brokernel_add_test(test_telemetry)
brokernel_add_test(test_diagnostics)
brokernel_add_test(test_stdlib_domains)
brokernel_add_test(test_lang_upgrades)
brokernel_add_test(test_lang_ergonomics)
brokernel_add_test(test_hints)

add_library(brokernel_c_headers_check STATIC test_c_headers.c)
target_link_libraries(brokernel_c_headers_check PRIVATE brokernel)
set_target_properties(brokernel_c_headers_check PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(brokernel_c_headers_check PRIVATE -std=c11 -Wall -Wextra -Werror)
endif()

add_executable(test_c_api test_c_api.c)
target_link_libraries(test_c_api PRIVATE brokernel)
set_target_properties(test_c_api PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
)
if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(test_c_api PRIVATE -std=c11 -Wall -Wextra)
endif()
if(UNIX AND NOT APPLE)
    target_link_libraries(test_c_api PRIVATE m)
endif()
add_test(NAME test_c_api COMMAND test_c_api)
# The bro.kernel binding, in a build with BROKERNEL_ENABLE_API.
if(TARGET brokernel_api)
    brokernel_add_test(test_kernel_api)
    target_link_libraries(test_kernel_api PRIVATE brokernel_api)
    brokernel_add_test(test_kernel_graph_simd)
    target_link_libraries(test_kernel_graph_simd PRIVATE brokernel_api)
    if(WIN32)
        add_custom_command(TARGET test_kernel_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:test_kernel_api> $<TARGET_FILE_DIR:test_kernel_api>
            COMMAND_EXPAND_LISTS)
        add_custom_command(TARGET test_kernel_graph_simd POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:test_kernel_graph_simd> $<TARGET_FILE_DIR:test_kernel_graph_simd>
            COMMAND_EXPAND_LISTS)
    endif()
endif()
