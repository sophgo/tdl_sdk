if("${MLIR_SDK_ROOT}" STREQUAL "")
  message(FATAL_ERROR "You must set MLIR_SDK_ROOT before building IVE library.")
elseif(EXISTS "${MLIR_SDK_ROOT}")
  message("-- Found MLIR_SDK_ROOT (directory: ${MLIR_SDK_ROOT})")
else()
  message(FATAL_ERROR "${MLIR_SDK_ROOT} is not a valid folder.")
endif()

if("${CVI_PLATFORM}" STREQUAL "88a2")
  set(MLIR_INCLUDES ${MLIR_SDK_ROOT}/libsophon-0.4.9/include/)
elseif("${CVI_PLATFORM}" STREQUAL "CV184X")
  set(MLIR_INCLUDES ${MLIR_SDK_ROOT}/include/)
elseif("${CVI_PLATFORM}" STREQUAL "BM1688")
  set(MLIR_INCLUDES ${MLIR_SDK_ROOT}/include/)
elseif("${CVI_PLATFORM}" STREQUAL "BM1684X")
  set(MLIR_INCLUDES ${MLIR_SDK_ROOT}/include/)
elseif("${CVI_PLATFORM}" STREQUAL "BM1684")
  set(MLIR_INCLUDES ${MLIR_SDK_ROOT}/include/)  
else()
  set(MLIR_INCLUDES ${MLIR_SDK_ROOT}/include/)
endif()

if("${CVI_PLATFORM}" STREQUAL "88a2")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/libsophon-0.4.9/lib/libbmrt.so
      ${MLIR_SDK_ROOT}/libsophon-0.4.9/lib/libbmlib.so
  )
  set(MLIR_LIBS_STATIC
      ${MLIR_SDK_ROOT}/libsophon-0.4.9/lib/libbmrt.a
      ${MLIR_SDK_ROOT}/libsophon-0.4.9/lib/libbmlib.a
      ${MLIR_SDK_ROOT}/libsophon-0.4.9/lib/libbmodel.a
      ${MLIR_SDK_ROOT}/lib/libz.a
)
elseif("${CVI_PLATFORM}" STREQUAL "CV181X" OR "${CVI_PLATFORM}" STREQUAL "CV180X" OR "${CVI_PLATFORM}" STREQUAL "CV190X")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libcnpy.so
      ${MLIR_SDK_ROOT}/lib/libcvikernel.so
      ${MLIR_SDK_ROOT}/lib/libcviruntime.so
      )
  if("${CVI_PLATFORM}" STREQUAL "CV190X")
    # libcvi_ive_tpu.so 依赖 libcvimath.so 的 cvm_* 符号；显式加入链接与安装列表，
    # 避免链接器无法从 NEEDED 解析。
    list(APPEND MLIR_LIBS ${MLIR_SDK_ROOT}/lib/libcvimath.so)
  endif()
  set(MLIR_LIBS_STATIC
      ${MLIR_SDK_ROOT}/lib/libcviruntime-static.a
      ${MLIR_SDK_ROOT}/lib/libcvikernel-static.a
      ${MLIR_SDK_ROOT}/lib/libcnpy.a
      )
  if("${CVI_PLATFORM}" STREQUAL "CV190X")
    list(APPEND MLIR_LIBS_STATIC ${MLIR_SDK_ROOT}/lib/libcvimath-static.a)
  endif()
elseif("${CVI_PLATFORM}" STREQUAL "CV184X")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libbmrt.so
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libmodel_combine.so
  )
  set(MLIR_LIBS_STATIC
      ${MLIR_SDK_ROOT}/lib/libbmrt.a
      ${MLIR_SDK_ROOT}/lib/libbmlib.a
      ${MLIR_SDK_ROOT}/lib/libbmodel.a
)
elseif("${CVI_PLATFORM}" STREQUAL "BM1688")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libbmrt.so
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libcmodel.so
  )
  set(MLIR_LIBS_STATIC
      ${MLIR_SDK_ROOT}/lib/libbmrt.a
      ${MLIR_SDK_ROOT}/lib/libbmlib.a
      ${MLIR_SDK_ROOT}/lib/lib/libbmodel.a
  )
elseif("${CVI_PLATFORM}" STREQUAL "BM1684X")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libbmrt.so
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libbmjpuapi.so
      ${MLIR_SDK_ROOT}/lib/libbmjpulite.so
      ${MLIR_SDK_ROOT}/lib/libbmcv.so
      ${MLIR_SDK_ROOT}/lib/libbmvpuapi.so
      ${MLIR_SDK_ROOT}/lib/libyuv.so
      ${MLIR_SDK_ROOT}/lib/libbmvpulite.so.0
      ${MLIR_SDK_ROOT}/lib/libbmvideo.so.0
      ${MLIR_SDK_ROOT}/lib/libbmion.so.0
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libyuv.so
      ${MLIR_SDK_ROOT}/lib/libvpp_cmodel.so
  )
elseif("${CVI_PLATFORM}" STREQUAL "BM1684")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libbmrt.so
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libbmjpuapi.so
      ${MLIR_SDK_ROOT}/lib/libbmjpulite.so
      ${MLIR_SDK_ROOT}/lib/libbmcv.so
      ${MLIR_SDK_ROOT}/lib/libbmvpuapi.so
      ${MLIR_SDK_ROOT}/lib/libyuv.so
      ${MLIR_SDK_ROOT}/lib/libbmvpulite.so.0
      ${MLIR_SDK_ROOT}/lib/libbmvideo.so.0
      ${MLIR_SDK_ROOT}/lib/libbmion.so.0
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libyuv.so
      ${MLIR_SDK_ROOT}/lib/libvpp_cmodel.so
  )
elseif("${CVI_PLATFORM}" STREQUAL "CMODEL_CV184X")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libbmlib.so
      ${MLIR_SDK_ROOT}/lib/libbmlib.so.0
      ${MLIR_SDK_ROOT}/lib/libbmrt.so
      ${MLIR_SDK_ROOT}/lib/libcmodel.so
      ${MLIR_SDK_ROOT}/lib/libcpuop.so
      ${MLIR_SDK_ROOT}/lib/libmodel_combine.so
      ${MLIR_SDK_ROOT}/lib/libusercpu.so
  )
  set(MLIR_LIBS_STATIC
      ${MLIR_SDK_ROOT}/lib/libbmrt.a
      ${MLIR_SDK_ROOT}/lib/lib/libbmodel.a
  )
elseif("${CVI_PLATFORM}" STREQUAL "CMODEL_CV181X")
  set(MLIR_LIBS
      ${MLIR_SDK_ROOT}/lib/libcnpy.so
      ${MLIR_SDK_ROOT}/lib/libcvikernel.so
      # ${MLIR_SDK_ROOT}/lib/libcvimath.so
      ${MLIR_SDK_ROOT}/lib/libcviruntime.so)
  set(MLIR_LIBS_STATIC
      ${MLIR_SDK_ROOT}/lib/libcvikernel-static.a
      # ${MLIR_SDK_ROOT}/lib/libcvimath.so
      ${MLIR_SDK_ROOT}/lib/libcviruntime-static.a
      ${MLIR_SDK_ROOT}/lib/libcnpy.a)
endif()

if("${CVI_PLATFORM}" STREQUAL "BM1688")
  return()
endif()

set(MLIR_PATH ${CMAKE_INSTALL_PREFIX}/sample/tpu)
install(FILES ${MLIR_LIBS} DESTINATION ${MLIR_PATH}/lib)
install(DIRECTORY ${MLIR_INCLUDES} DESTINATION ${MLIR_PATH}/include)
