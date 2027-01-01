cmake_minimum_required(VERSION 3.22.1)
project(qi_jni C)

set(QI_CORE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/qi_core")

add_library(qi_jni SHARED
    qi_jni.c
    "${QI_CORE_DIR}/qi_prompt.c"
    "${QI_CORE_DIR}/qi_tdb.c"
    "${QI_CORE_DIR}/qi_vault.c"
    "${QI_CORE_DIR}/qi_audio_hook.c"
    "${QI_CORE_DIR}/qi_math_eval.c"
    "${QI_CORE_DIR}/qi_base3.c"
    "${QI_CORE_DIR}/qi_formula.c"
    "${QI_CORE_DIR}/qi_b3_plastic.c"
    "${QI_CORE_DIR}/qi_bpe.c"
    "${QI_CORE_DIR}/qi_gguf2tdb3.c"
    "${QI_CORE_DIR}/qi_cpu_sim.c"
    "${QI_CORE_DIR}/qi_c_vm.c"
)

target_include_directories(qi_jni PRIVATE
    "${QI_CORE_DIR}"
)

target_compile_definitions(qi_jni PRIVATE
    _GNU_SOURCE
)

target_compile_options(qi_jni PRIVATE
    -std=c11
    -O3
    -fomit-frame-pointer
    -Wall
    -Wextra
)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(qi_jni PRIVATE
        -march=armv8.2-a+dotprod+fp16
    )
endif()

find_library(log-lib log)

target_link_libraries(qi_jni
    ${log-lib}
    m
)

# ============================================================================
# Optional QI-Base3-Vision Module (`libqi_b3_vision.so`)
# Completely decoupled from `libqi_jni.so` — only loaded at runtime if the
# user enables the Base-3 Vision module (0 bytes RAM when disabled!).
# ============================================================================
set(QI_VISION_DIR "${CMAKE_CURRENT_SOURCE_DIR}/qi_vision")

add_library(qi_b3_vision SHARED
    "${QI_VISION_DIR}/qi_b3_gemm.c"
    "${QI_VISION_DIR}/qi_dit.c"
    "${QI_VISION_DIR}/qi_qwen3_enc.c"
    "${QI_VISION_DIR}/qi_vae.c"
    "${QI_VISION_DIR}/qi_vae_model.c"
    "${QI_VISION_DIR}/qi_convert.c"
    "${QI_VISION_DIR}/qi_vision_api.c"
    "${QI_VISION_DIR}/qi_vision_module.c"
    "${QI_VISION_DIR}/qi_vision_jni.c"
)

target_include_directories(qi_b3_vision PRIVATE
    "${QI_VISION_DIR}"
)

target_compile_definitions(qi_b3_vision PRIVATE
    _GNU_SOURCE
)

target_compile_options(qi_b3_vision PRIVATE
    -std=c11
    -O3
    -fomit-frame-pointer
    -Wall
    -Wextra
)

if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(qi_b3_vision PRIVATE
        -march=armv8.2-a+dotprod+fp16
    )
endif()

target_link_libraries(qi_b3_vision
    ${log-lib}
    m
    dl
)

