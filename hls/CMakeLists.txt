cmake_minimum_required(VERSION 3.16)
project(SAR_DDC_HLS CXX)

# HLS C simulation: compiles the design + testbench

set(XILINX_HLS "$ENV{XILINX_HLS}" CACHE PATH "Vitis HLS install root (contains include/ap_int.h)")

string(REPLACE "\"" "" XILINX_HLS "${XILINX_HLS}") #CLion adds the quotes from the env var
if(NOT IS_DIRECTORY "${XILINX_HLS}/include")
  message(FATAL_ERROR "XILINX_HLS must point to a Vitis HLS install (missing ${XILINX_HLS}/include); pass -DXILINX_HLS=<path> or -DBUILD_HLS_CSIM=OFF")
endif()

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(log_norm_csim
  src/log_norm_top.cpp
  tb/log_norm_tb.cpp)
target_include_directories(log_norm_csim PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${XILINX_HLS}/include)


target_compile_options(log_norm_csim PRIVATE -Wno-unknown-pragmas -Wno-unused-label)

add_custom_target(csim_log_norm
  COMMAND log_norm_csim
  DEPENDS log_norm_csim
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "HLS C simulation: log_norm"
  VERBATIM)
