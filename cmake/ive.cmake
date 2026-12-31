if(${CVI_PLATFORM} STREQUAL "BM1688" OR ${CVI_PLATFORM} STREQUAL "88a2")
    return()
endif()

if(USE_TPU_IVE)
    if("${TPU_IVE_SDK_ROOT}" STREQUAL "")
        message(FATAL_ERROR "Missing ${TPU_IVE_SDK_ROOT}.")
    elseif(EXISTS "${TPU_IVE_SDK_ROOT}")
        message("-- Found TPU_IVE_SDK_ROOT (directory: ${TPU_IVE_SDK_ROOT})")
    else()
        message(FATAL_ERROR "${TPU_IVE_SDK_ROOT} is not a valid folder.")
    endif()

    set(IVE_INCLUDES ${TPU_IVE_SDK_ROOT}/include/)
    set(IVE_LIBS     ${TPU_IVE_SDK_ROOT}/lib/libcvi_ive_tpu.so)
    if("${CVI_PLATFORM}" STREQUAL "CV190X")
        # CV190X 的 TPU IVE 由 ive 仓库直接装到 TPU_IVE_SDK_ROOT，静态库名为
        # libcvi_ive_tpu-static.a；它引用 cvimath 的 cvm_* 符号，静态链接时
        # 需一并带上 libcvimath-static.a。
        set(IVE_LIBS_STATIC
            ${TPU_IVE_SDK_ROOT}/lib/libcvi_ive_tpu-static.a
            ${MLIR_SDK_ROOT}/lib/libcvimath-static.a)
    else()
        set(IVE_LIBS_STATIC ${MIDDLEWARE_SDK_ROOT}/lib/libcvi_ive_tpu.a)
    endif()

    add_definitions(-DUSE_TPU_IVE)

    set(IVE_PATH ${CMAKE_INSTALL_PREFIX}/sample/ive)
    install(DIRECTORY ${TPU_IVE_SDK_ROOT}/include/ DESTINATION ${IVE_PATH}/include)
    install(DIRECTORY ${TPU_IVE_SDK_ROOT}/lib DESTINATION ${IVE_PATH})
else()
    # Use standalone IVE hardware
    set(IVE_INCLUDES ${MIDDLEWARE_SDK_ROOT}/include/)
    if(EXISTS "${MIDDLEWARE_SDK_ROOT}/lib/libcvi_ive.so")
        set(IVE_LIBS ${MIDDLEWARE_SDK_ROOT}/lib/libcvi_ive.so)
        set(IVE_LIBS_STATIC ${MIDDLEWARE_SDK_ROOT}/lib/libcvi_ive.a)
    else()
        set(IVE_LIBS)
    endif()
endif()