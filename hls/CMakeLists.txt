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

# PatchDiff is shared with inference_cpp (library target patch_diff there); compiled from its source here
# because this project does not build inference_cpp.
add_executable(log_norm_csim
  src/log_norm_top.cpp
  tb/log_norm_tb.cpp
  ../inference_cpp/src/tools/PatchDiff.cpp)
target_include_directories(log_norm_csim PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/../inference_cpp/src
  ${XILINX_HLS}/include)


target_compile_options(log_norm_csim PRIVATE -Wno-unknown-pragmas -Wno-unused-label)

# Vitis C-sim math: hls::log etc. live in the csim libraries, not in the headers.
# Mirrors the link line in <vitis_work>/hls/csim/build/Makefile.rules (__SIM_MATHHLS__, __SIM_FPO__).
target_compile_definitions(log_norm_csim PRIVATE __VITIS_HLS__ __HLS_CSIM__ __SIM_FPO__ __SIM_MATHHLS__ __DSP48E2__)
target_link_directories(log_norm_csim PRIVATE ${XILINX_HLS}/lnx64/lib/csim ${XILINX_HLS}/lnx64/tools/fpo_v7_1)
target_link_libraries(log_norm_csim PRIVATE
  hlsm-CLANG39 hlsmc++-CLANG39 gmp mpfr Ip_floating_point_v7_1_bitacc_cmodel)
set_target_properties(log_norm_csim PROPERTIES BUILD_RPATH "${XILINX_HLS}/lnx64/lib/csim;${XILINX_HLS}/lnx64/tools/fpo_v7_1")

add_custom_target(csim_log_norm
  COMMAND log_norm_csim
  DEPENDS log_norm_csim
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "HLS C simulation: log_norm"
  VERBATIM)

# Generator for the entropy_encode EB tables. Run manually:
#   gen_eb_tables <model_dir> hls/src/gen <out_fix>
add_executable(gen_eb_tables
  tools/gen_eb_tables.cpp
  ../inference_cpp/src/entropy_models.cpp
  ../inference_cpp/src/rans/rans_interface_cxx.cpp
  ../inference_cpp/src/rans/rans_profile.cpp)
target_include_directories(gen_eb_tables PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../inference_cpp/src
  ${CMAKE_CURRENT_SOURCE_DIR}/../inference_cpp/src/rans
  ${XILINX_HLS}/include)
set_target_properties(gen_eb_tables PROPERTIES CXX_STANDARD 17)
# Comment block put at the top of the generated header; read each time the generator runs.
target_compile_definitions(gen_eb_tables PRIVATE
  EB_DISCLAIMER_FILE="${CMAKE_CURRENT_SOURCE_DIR}/tools/eb_disclaimer.txt")

# Prints the range of lut - offset for the tables in src/gen/eb_tables.hpp. Run manually.
# Not part of the default build, as the generated header is missing on a fresh clone.
add_executable(value_range EXCLUDE_FROM_ALL tools/value_range.cpp)
target_include_directories(value_range PRIVATE ${XILINX_HLS}/include)

add_executable(entropy_encode_csim
  src/entropy_encode_top.cpp
  tb/entropy_encode_tb.cpp)
target_include_directories(entropy_encode_csim PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/../inference_cpp/src
  ${XILINX_HLS}/include)
target_compile_options(entropy_encode_csim PRIVATE -Wno-unknown-pragmas -Wno-unused-label)
target_compile_definitions(entropy_encode_csim PRIVATE __VITIS_HLS__ __HLS_CSIM__)

add_custom_target(csim_entropy_encode
  COMMAND entropy_encode_csim
  DEPENDS entropy_encode_csim
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
  COMMENT "HLS C simulation: entropy_encode"
  VERBATIM)

# Removes only the HLS csim build outputs in this build tree (the Vitis work dir is untouched).
add_custom_target(clean_hls
  COMMAND ${CMAKE_COMMAND} -E rm -f $<TARGET_FILE:log_norm_csim>
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/log_norm_csim.dir
  COMMAND ${CMAKE_COMMAND} -E rm -f $<TARGET_FILE:entropy_encode_csim>
  COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/entropy_encode_csim.dir
  COMMENT "Removing HLS build outputs"
  VERBATIM)
