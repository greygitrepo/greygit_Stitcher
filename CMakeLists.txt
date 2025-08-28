cmake_minimum_required(VERSION 3.16)
project(Stitcher CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# -----------------------------
# OpenCV
# -----------------------------
find_package(OpenCV REQUIRED)

# -----------------------------
# ONNX Runtime (headers & lib)
# 기본 설치 경로(/usr/local)를 우선 시도하고,
# 사용자가 -DONNXRUNTIME_* 로 오버라이드 가능
# -----------------------------
set(ONNXRUNTIME_HINT_INCLUDE "/usr/local/include/onnxruntime" CACHE PATH "onnxruntime include hint")
set(ONNXRUNTIME_HINT_LIBDIR  "/usr/local/lib"                 CACHE PATH "onnxruntime lib directory hint")

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h onnxruntime_c_api.h
    HINTS ${ONNXRUNTIME_HINT_INCLUDE} /usr/include/onnxruntime /usr/include
)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS ${ONNXRUNTIME_HINT_LIBDIR} /usr/lib /usr/lib/x86_64-linux-gnu
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "onnxruntime not found.
  ONNXRUNTIME_INCLUDE_DIR='${ONNXRUNTIME_INCLUDE_DIR}'
  ONNXRUNTIME_LIB='${ONNXRUNTIME_LIB}'
  Hint with: -DONNXRUNTIME_HINT_INCLUDE=/path/to/include/onnxruntime -DONNXRUNTIME_HINT_LIBDIR=/path/to/lib")
endif()

message(STATUS "ONNXRuntime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNXRuntime lib    : ${ONNXRUNTIME_LIB}")

# (선택) CUDA provider 라이브러리도 있으면 같이 링크
find_library(ONNXRUNTIME_CUDA_LIB
    NAMES onnxruntime_providers_cuda
    HINTS ${ONNXRUNTIME_HINT_LIBDIR} /usr/lib /usr/lib/x86_64-linux-gnu
)

# -----------------------------
# Threads (pthread)
# -----------------------------
find_package(Threads REQUIRED)

# -----------------------------
# 소스/타겟
# -----------------------------
file(GLOB SOURCES
    src/*.cpp
    detection_model/src/*.cpp
)

add_executable(stitcher ${SOURCES})

target_include_directories(stitcher PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${ONNXRUNTIME_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/detection_model/include
)

target_link_libraries(stitcher PRIVATE
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIB}
    Threads::Threads
    dl
    m
)

# CUDA provider 라이브러리가 있으면 추가 링크
if(ONNXRUNTIME_CUDA_LIB)
    target_link_libraries(stitcher PRIVATE ${ONNXRUNTIME_CUDA_LIB})
endif()

# -----------------------------
# 런타임 RPATH 설정 (/usr/local/lib 에 설치된 onnxruntime 찾도록)
# -----------------------------
set_target_properties(stitcher PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_HINT_LIBDIR}"
    INSTALL_RPATH "${ONNXRUNTIME_HINT_LIBDIR}"
    INSTALL_RPATH_USE_LINK_PATH ON
)