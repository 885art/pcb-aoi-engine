cmake_minimum_required(VERSION 3.22)
project(pcb_aoi_cpp LANGUAGES CXX)

option(PCB_AOI_CPU_ONLY "Build only the CUDA-free parity module (used by CI)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(pcb_aoi_cpu src/bind_cpu.cpp)
target_include_directories(pcb_aoi_cpu PRIVATE include)

if(PCB_AOI_CPU_ONLY)
  return()
endif()

# CUDA and TensorRT libraries come from the project's pip wheels, so no system CUDA is needed.
set(SITE_PACKAGES "" CACHE PATH "site-packages holding nvidia/ and tensorrt_libs/")
set(TRT_INCLUDE_DIR "" CACHE PATH "TensorRT C++ headers (cpp/build.sh fetches them)")
if(NOT EXISTS "${TRT_INCLUDE_DIR}/NvInferRuntime.h")
  message(FATAL_ERROR "TRT_INCLUDE_DIR has no NvInferRuntime.h. Run cpp/build.sh.")
endif()

find_library(CUDART_LIB NAMES libcudart.so.12 PATHS "${SITE_PACKAGES}/nvidia/cuda_runtime/lib" REQUIRED NO_DEFAULT_PATH)
find_library(NVRTC_LIB NAMES libnvrtc.so.12 PATHS "${SITE_PACKAGES}/nvidia/cuda_nvrtc/lib" REQUIRED NO_DEFAULT_PATH)
find_library(NVINFER_LIB NAMES libnvinfer.so.10 PATHS "${SITE_PACKAGES}/tensorrt_libs" REQUIRED NO_DEFAULT_PATH)
find_library(CUDA_DRIVER_LIB NAMES libcuda.so.1 cuda PATHS /usr/lib/wsl/lib /usr/lib/x86_64-linux-gnu REQUIRED)

add_library(pcb_aoi_core STATIC src/pipeline.cpp)
target_include_directories(pcb_aoi_core PUBLIC include)
target_include_directories(pcb_aoi_core SYSTEM PRIVATE
  "${TRT_INCLUDE_DIR}"
  "${SITE_PACKAGES}/nvidia/cuda_runtime/include"
  "${SITE_PACKAGES}/nvidia/cuda_nvcc/include"  # only for the crt/ headers
  "${SITE_PACKAGES}/nvidia/cuda_nvrtc/include")
target_link_libraries(pcb_aoi_core PUBLIC ${NVINFER_LIB} ${CUDART_LIB} ${NVRTC_LIB} ${CUDA_DRIVER_LIB})

set(CMAKE_BUILD_RPATH
  "${SITE_PACKAGES}/tensorrt_libs"
  "${SITE_PACKAGES}/nvidia/cuda_runtime/lib"
  "${SITE_PACKAGES}/nvidia/cuda_nvrtc/lib"
  /usr/lib/wsl/lib)

pybind11_add_module(pcb_aoi_cpp src/bind_gpu.cpp)
target_link_libraries(pcb_aoi_cpp PRIVATE pcb_aoi_core)
add_executable(pcb_aoi_bench src/bench_main.cpp)
target_link_libraries(pcb_aoi_bench PRIVATE pcb_aoi_core)
