cmake_minimum_required(VERSION 3.24)
project(brokernel VERSION 0.1.0 LANGUAGES C CXX)

# Dependencies (cmake/bro_deps.cmake): an existing target (e.g. from bro or
# find_package(brass CONFIG)) wins, else ../<name> beside the project, else
# the head of its main, fetched at configure.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/bro_deps.cmake)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(MSVC)
    add_compile_options(/MP /permissive- /utf-8)
endif()

option(BROKERNEL_BUILD_TESTS "Build the brokernel test suite" ${PROJECT_IS_TOP_LEVEL})
option(BROKERNEL_BUILD_BENCH "Build the brokernel hill-climb benchmark harness" ${PROJECT_IS_TOP_LEVEL})
option(BROKERNEL_BUILD_TOOLS "Build brokernel CLI tools" ${PROJECT_IS_TOP_LEVEL})
option(BROKERNEL_BUILD_SHARED "Build the shared brokernel library" OFF)
option(BROKERNEL_INSTALL "Enable CMake install targets" ${PROJECT_IS_TOP_LEVEL})

# brass: the code generator kernels lower into (MIR -> SPIR-V for the GPU,
# x64 / arm64 for the CPU). Try pre-installed find_package(brass) first, then
# fall back to bro_dependency (sibling tree or FetchContent).
set(_brokernel_brass_from_dep OFF)
if(NOT TARGET brass::brass AND NOT TARGET brass)
    find_package(brass CONFIG QUIET)
endif()
if(NOT TARGET brass::brass AND NOT TARGET brass)
    bro_dependency(brass GITHUB wlejon/brass
        OPTIONS BRASS_INSTALL=${BROKERNEL_INSTALL} BRASS_BUILD_TESTS=OFF BRASS_BUILD_TOOLS=OFF)
    set(_brokernel_brass_from_dep ON)
endif()

if(TARGET brass::brass)
    set(_brokernel_brass_target brass::brass)
else()
    set(_brokernel_brass_target brass)
endif()

set(BROKERNEL_SOURCES
    src/brokernel.cpp
    src/brokernel_c.cpp
    src/runtime_gpu.cpp
    src/ast_cache.cpp
    src/compile_cache.cpp
    src/compile_cache_builds.cpp
    src/compile_result.cpp
    src/cpu_build_install.cpp
    src/compile_result_io.cpp
    src/kernel_report.cpp
    src/kernel_verify.cpp
    src/kernel_prove.cpp
    src/kernel_repair.cpp
    src/runtime_cpu.cpp
    src/runtime_checks.cpp
    src/runtime_knobs.cpp
    src/diagnostics.cpp
    src/types.cpp
    src/lexer.cpp
    src/parser.cpp
    src/parser_decls.cpp
    src/stdlib_modules.cpp
    src/stdlib_domain.cpp
    src/stdlib_noise_core.cpp
    src/stdlib_noise_3d.cpp
    src/stdlib_noise_fractal_warp.cpp
    src/sema.cpp
    src/sema_lang.cpp
    src/sema_const.cpp
    src/sema_check.cpp
    src/sema_ext.cpp
    src/sema_builtins.cpp
    src/sema_methods.cpp
    src/sema_rayquery.cpp
    src/sema_ad.cpp
    src/sema_ad_rules.cpp
    src/sema_ad_knobs.cpp
    src/sema_ad_vjp.cpp
    src/sema_ad_vjp_bwd.cpp
    src/sema_ad_vjp_flow.cpp
    src/sema_ad_vjp_loop.cpp
    src/sema_ad_mir.cpp
    src/sema_quad.cpp
    src/hints.cpp
    src/lowering_mir.cpp
    src/lowering_cpu.cpp
    src/lowering_point_batch.cpp
    src/lowering_expr.cpp
    src/lowering_calls.cpp
    src/lowering_math.cpp
    src/lowering_ops.cpp
    src/lowering_block.cpp
    src/lowering_atomic.cpp
    src/lowering_checks.cpp
    src/lowering_df32.cpp
    src/lowering_direct_cpu.cpp
    src/lowering_store_place.cpp
    src/lowering_telemetry.cpp
    src/lowering_texture.cpp
    src/lowering_rayquery.cpp
)

# brokernel::source_fingerprint() (compile_cache.cpp): a hash of every file
# of the compiler, recomputed at build time when one changes
# (cmake/brokernel_source_fingerprint.cmake). The compile cache keys on it, so
# an entry outlives a relink of the binary brokernel is linked into.
file(GLOB_RECURSE _brokernel_fingerprint_inputs CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*"
    "${CMAKE_CURRENT_SOURCE_DIR}/include/*")
list(FILTER _brokernel_fingerprint_inputs EXCLUDE REGEX "/src/api/")
set(_brokernel_fingerprint_cpp "${CMAKE_CURRENT_BINARY_DIR}/generated/brokernel_source_fingerprint.cpp")
add_custom_command(
    OUTPUT "${_brokernel_fingerprint_cpp}"
    COMMAND "${CMAKE_COMMAND}" "-DBROKERNEL_ROOT=${CMAKE_CURRENT_SOURCE_DIR}" "-DOUT=${_brokernel_fingerprint_cpp}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brokernel_source_fingerprint.cmake"
    DEPENDS ${_brokernel_fingerprint_inputs} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brokernel_source_fingerprint.cmake"
    COMMENT "Fingerprinting brokernel's sources"
    VERBATIM)
list(APPEND BROKERNEL_SOURCES "${_brokernel_fingerprint_cpp}")

add_library(brokernel STATIC ${BROKERNEL_SOURCES})
add_library(brokernel::brokernel ALIAS brokernel)
target_include_directories(brokernel
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(brokernel PUBLIC ${_brokernel_brass_target})
if(APPLE)
    target_link_libraries(brokernel PUBLIC $<$<LINK_LANGUAGE:C>:-lc++>)
elseif(UNIX)
    target_link_libraries(brokernel PUBLIC $<$<LINK_LANGUAGE:C>:-lstdc++>)
endif()
target_compile_features(brokernel PUBLIC cxx_std_20)

if(BROKERNEL_BUILD_SHARED)
    add_library(brokernel_shared SHARED ${BROKERNEL_SOURCES})
    add_library(brokernel::shared ALIAS brokernel_shared)
    set_target_properties(brokernel_shared PROPERTIES
        OUTPUT_NAME brokernel
        EXPORT_NAME shared
        MACOSX_RPATH ON
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
    )
    target_include_directories(brokernel_shared
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    )
    target_compile_definitions(brokernel_shared PRIVATE BROKERNEL_BUILDING_SHARED)
    if(WIN32)
        target_compile_definitions(brokernel_shared PUBLIC BROKERNEL_SHARED)
    endif()
    target_link_libraries(brokernel_shared PRIVATE ${_brokernel_brass_target})
    target_compile_features(brokernel_shared PUBLIC cxx_std_20)
endif()

# --- The bronze JavaScript API (bro.kernel) ---
# Off unless asked for: bro, the one consumer that wants it, forces
# BROKERNEL_ENABLE_API ON, so nothing else needs bronze checked out.
option(BROKERNEL_ENABLE_API "Build the bronze JavaScript API (bro.kernel)" OFF)
if(BROKERNEL_ENABLE_API)
    bro_dependency(bronze GITHUB wlejon/bronze TARGET bronze_runtime_shared
                   OPTIONS BRONZE_BUILD_SHARED_RUNTIME=ON BRONZE_BUILD_TESTS=OFF)
    add_subdirectory(src/api)
endif()

if(BROKERNEL_BUILD_TOOLS)
    add_executable(brokernel-check tools/brokernel_check.cpp)
    target_link_libraries(brokernel-check PRIVATE brokernel)
endif()

if(BROKERNEL_BUILD_BENCH)
    add_executable(bench_hillclimb
        bench/bench_hillclimb.cpp
        bench/bench_hillclimb_common.cpp
        bench/bench_hillclimb_glsl_noise.cpp
        bench/bench_hillclimb_stencil.cpp
        bench/bench_hillclimb_shipped.cpp
        tests/no_dialogs.cpp
    )
    target_link_libraries(bench_hillclimb PRIVATE brokernel)
    target_compile_definitions(bench_hillclimb PRIVATE
        BROKERNEL_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        BROKERNEL_NOISE_REFERENCE="${CMAKE_CURRENT_SOURCE_DIR}/tests/noise_reference.bin")
    if(MSVC)
        target_compile_options(bench_hillclimb PRIVATE /W4 /permissive- /utf-8)
    endif()
endif()

if(BROKERNEL_INSTALL)
    set(_brokernel_install_targets brokernel)
    if(BROKERNEL_BUILD_SHARED)
        list(APPEND _brokernel_install_targets brokernel_shared)
    endif()

    install(TARGETS ${_brokernel_install_targets}
        EXPORT brokernelTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )

    if(BROKERNEL_BUILD_TOOLS)
        install(TARGETS brokernel-check
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()

    # api.h is an in-tree bridge to src/api/api.h (for bro); exclude from standalone install
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/brokernel"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        PATTERN "api.h" EXCLUDE)

    install(EXPORT brokernelTargets
        FILE brokernelTargets.cmake
        NAMESPACE brokernel::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/brokernel")

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brokernelConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/brokernelConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/brokernel")

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/brokernelConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion)

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/brokernelConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/brokernelConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/brokernel")

    if(IS_ABSOLUTE "${CMAKE_INSTALL_LIBDIR}")
        set(BROKERNEL_PC_PREFIX "${CMAKE_INSTALL_PREFIX}")
        set(BROKERNEL_PC_LIBDIR "${CMAKE_INSTALL_LIBDIR}")
    else()
        # Any absolute root works for the relative walk ("/" is not one on Windows).
        set(_bk_pc_root "${PROJECT_BINARY_DIR}/pc-root")
        file(RELATIVE_PATH _bk_pc_rel "${_bk_pc_root}/${CMAKE_INSTALL_LIBDIR}/pkgconfig" "${_bk_pc_root}")
        string(REGEX REPLACE "/$" "" _bk_pc_rel "${_bk_pc_rel}")
        set(BROKERNEL_PC_PREFIX "\${pcfiledir}/${_bk_pc_rel}")
        set(BROKERNEL_PC_LIBDIR "\${prefix}/${CMAKE_INSTALL_LIBDIR}")
    endif()
    if(IS_ABSOLUTE "${CMAKE_INSTALL_INCLUDEDIR}")
        set(BROKERNEL_PC_INCLUDEDIR "${CMAKE_INSTALL_INCLUDEDIR}")
    else()
        set(BROKERNEL_PC_INCLUDEDIR "\${prefix}/${CMAKE_INSTALL_INCLUDEDIR}")
    endif()
    set(BROKERNEL_PC_LIBS_PRIVATE "")
    if(APPLE)
        set(BROKERNEL_PC_LIBS_PRIVATE "-lc++")
    elseif(UNIX)
        set(BROKERNEL_PC_LIBS_PRIVATE "-lstdc++ -lm")
    endif()

    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/brokernel.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/brokernel.pc"
        @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/brokernel.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")

    if(_brokernel_brass_from_dep)
        set(_brokernel_brass_bin_dir "${FETCHCONTENT_BASE_DIR}/brass-build")
        install(CODE "if(NOT CMAKE_INSTALL_LOCAL_ONLY AND EXISTS \"${_brokernel_brass_bin_dir}/cmake_install.cmake\")\n  include(\"${_brokernel_brass_bin_dir}/cmake_install.cmake\")\nendif()")
    endif()
endif()

if(BROKERNEL_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
