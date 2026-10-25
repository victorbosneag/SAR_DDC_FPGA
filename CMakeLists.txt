cmake_minimum_required(VERSION 3.16)
project(SAR_DDC_FPGA CXX)

# Root entry point (used by the CLion project). Each C++ sub-project is added
# here; the Python code and the Makefile are not part of the CMake build.
# Dev host has no Vitis-AI VART/XIR: default the DPU path off (override with -DHAVE_DPU=ON).
set(HAVE_DPU OFF CACHE BOOL "Build with Vitis-AI VART/XIR DPU support")
set(HAVE_HLS_KERNEL ON CACHE BOOL "Build the hls_kernel library (inference_cpp/src/hls_kernel)")

add_subdirectory(inference_cpp)

# HLS C simulation (needs XILINX_HLS, env var or -D, pointing to a Vitis HLS install).
# Default ON so the IDE indexes hls/ sources; use -DBUILD_HLS_CSIM=OFF on hosts without Vitis.
option(BUILD_HLS_CSIM "Build the Vitis HLS C-simulation targets" ON)
if(BUILD_HLS_CSIM)
  add_subdirectory(hls)
endif()
