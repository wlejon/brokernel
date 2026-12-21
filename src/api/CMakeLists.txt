add_library(brokernel_api STATIC
    api.cpp
    api_async.cpp
    api_buffer.cpp
    api_diag.cpp
    api_fast.cpp
    api_bind.cpp
    api_batch.cpp
    api_graph.cpp
    api_fn.cpp
    api_knobs.cpp
    api_repair.cpp
    api_modules.cpp
    api_named.cpp
    api_reload.cpp
    api_struct_pack.cpp
)

target_include_directories(brokernel_api PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>
)

target_link_libraries(brokernel_api PUBLIC
    brokernel
    bronze_runtime_shared
)

target_compile_features(brokernel_api PUBLIC cxx_std_20)
