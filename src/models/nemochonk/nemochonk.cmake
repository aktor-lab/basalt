# src/models/nemochonk/nemochonk.cmake - NemoChonk-Nano-95B library, sm_120a/sm_121a kernels, and CPU tests.
# Included from CMakeLists.txt under `if(BASALT_MODEL_NEMOCHONK)`.

add_library(nemochonk_kernels_a STATIC
    src/models/nemochonk/kernels/mxfp8_mma.cu
    src/models/nemochonk/kernels/mxfp4_mma.cu
)
set_target_properties(nemochonk_kernels_a PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
target_include_directories(nemochonk_kernels_a
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(nemochonk_kernels_a PUBLIC ${_gpu_runtime_target})

add_library(nemochonk_kernels STATIC
    src/models/nemochonk/kernels/wide_residual.cu
    src/models/nemochonk/kernels/gdp_rank3.cu
    src/models/nemochonk/kernels/dsa_sparse_mqa.cu
    src/models/nemochonk/kernels/latent_moe.cu
    src/models/nemochonk/kernels/mxfp8_linear.cu
    src/models/nemochonk/kernels/exl3_linear.cu
    src/models/nemochonk/kernels/exl3_lmhead_screen.cu
    src/models/nemochonk/kernels/nemochonk_ops.cu
)
target_include_directories(nemochonk_kernels
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(nemochonk_kernels PUBLIC nemochonk_kernels_a ${_gpu_runtime_target})

add_library(nemochonk_vision STATIC
    src/models/nemochonk/vision/plan.cpp
    src/models/nemochonk/vision/encoder.cu
)
target_include_directories(nemochonk_vision
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(nemochonk_vision PUBLIC
    vision_core
    core
    platform
    ${_gpu_runtime_target}
    CUDA::cublas
)

add_library(model_nemochonk STATIC
    src/models/nemochonk/adapter.cpp
    src/models/nemochonk/pack.cpp
    src/models/nemochonk/overlay.cpp
    src/models/nemochonk/model.cpp
    src/models/nemochonk/forward.cpp
    src/models/nemochonk/session.cpp
    src/models/nemochonk/tokenizer/pretok_nemochonk.cpp
)
target_include_directories(model_nemochonk
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer
)
target_link_libraries(model_nemochonk PUBLIC
    model
    tokenizer
    nemochonk_kernels
    nemochonk_vision
    expert_tier
    kernels
    kernels_cpu
    core
    ${_gpu_runtime_target}
    CUDA::cublas
    CUDA::cublasLt
)

if(BUILD_TESTING)
    add_executable(nemochonk_pack_test
        src/models/nemochonk/pack_test.cpp
    )
    target_include_directories(nemochonk_pack_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer
                ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_pack_test PRIVATE model_nemochonk model_file grammar platform)
    basalt_cpu_test(NAME nemochonk_pack_test COMMAND nemochonk_pack_test)

    add_executable(nemochonk_tp2_math_test
        src/models/nemochonk/tp2_math_test.cpp
    )
    target_include_directories(nemochonk_tp2_math_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_tp2_math_test PRIVATE warnings)
    basalt_cpu_test(NAME nemochonk_tp2_math_test COMMAND nemochonk_tp2_math_test)

    add_executable(nemochonk_cpu_offload_oracle_test
        src/models/nemochonk/cpu_offload_oracle_test.cpp
    )
    target_include_directories(nemochonk_cpu_offload_oracle_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_cpu_offload_oracle_test PRIVATE kernels_cpu platform)
    basalt_cpu_test(NAME nemochonk_cpu_offload_oracle_test COMMAND nemochonk_cpu_offload_oracle_test)

    add_executable(nemochonk_overlay_test
        src/models/nemochonk/overlay_test.cpp
        src/models/nemochonk/overlay.cpp
    )
    target_include_directories(nemochonk_overlay_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_overlay_test PRIVATE kernels_cpu platform warnings)
    basalt_cpu_test(NAME nemochonk_overlay_test COMMAND nemochonk_overlay_test)

    add_executable(nemochonk_gpu_parity_test
        src/models/nemochonk/gpu_parity_test.cpp
    )
    target_include_directories(nemochonk_gpu_parity_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories}
    )
    target_link_libraries(nemochonk_gpu_parity_test PRIVATE nemochonk_kernels kernels_cpu platform ${_gpu_runtime_target} CUDA::cublas)
    basalt_gpu_test(NAME nemochonk_gpu_parity_test COMMAND nemochonk_gpu_parity_test)
    set_tests_properties(nemochonk_gpu_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(nemochonk_e2e_parity_test
        src/models/nemochonk/e2e_parity_test.cpp
    )
    target_include_directories(nemochonk_e2e_parity_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories}
    )
    target_link_libraries(nemochonk_e2e_parity_test PRIVATE model_nemochonk model_file platform)
    basalt_gpu_test(NAME nemochonk_e2e_parity_test COMMAND nemochonk_e2e_parity_test)
    set_tests_properties(nemochonk_e2e_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

    add_executable(nemochonk_vision_plan_test
        src/models/nemochonk/vision/plan_test.cpp
        src/models/nemochonk/vision/plan.cpp
    )
    target_include_directories(nemochonk_vision_plan_test
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_libraries(nemochonk_vision_plan_test PRIVATE vision_core warnings)
    basalt_cpu_test(NAME nemochonk_vision_plan_test COMMAND nemochonk_vision_plan_test)

    add_executable(nemochonk_vision_parity
        src/models/nemochonk/vision/parity.cpp
    )
    target_include_directories(nemochonk_vision_parity
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories}
    )
    target_link_libraries(nemochonk_vision_parity PRIVATE nemochonk_vision model_nemochonk model_file platform vision_core)
endif()
