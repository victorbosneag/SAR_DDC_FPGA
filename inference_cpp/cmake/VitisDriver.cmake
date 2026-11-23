# Sync / check the vendored Vitis HLS AXI driver for the log_norm IP.
#
# Run in script mode:
#   cmake -DMODE=sync|check -DEXPORT_ROOT=<.../impl/ip/drivers> -DVENDOR_DIR=<dir> -P VitisDriver.cmake
#
# EXPORT_ROOT holds one folder per IP version (hls_log_norm_v<N>/src). The folder
# name is matched by pattern, so a re-export under a new version is picked up
# without editing this file. Exactly one match is required.
#
# sync  copies the driver files into VENDOR_DIR and writes vitis_driver.stamp.
# check fails if a vendored file differs from the export. It is skipped when
#       EXPORT_ROOT does not exist (a clone without the hls/ tree).

set(DRIVER_FILES
    xhls_log_norm.h
    xhls_log_norm.c
    xhls_log_norm_hw.h
    xhls_log_norm_linux.c)

if(NOT DEFINED MODE OR NOT DEFINED EXPORT_ROOT OR NOT DEFINED VENDOR_DIR)
    message(FATAL_ERROR "VitisDriver.cmake needs -DMODE, -DEXPORT_ROOT and -DVENDOR_DIR")
endif()

if(NOT IS_DIRECTORY "${EXPORT_ROOT}")
    if(MODE STREQUAL "check")
        message(STATUS "Vitis driver check skipped: no export at ${EXPORT_ROOT}")
        return()
    endif()
    message(FATAL_ERROR "No Vitis HLS export at ${EXPORT_ROOT}")
endif()

file(GLOB IP_DIRS LIST_DIRECTORIES true "${EXPORT_ROOT}/hls_log_norm_v*/src")
list(LENGTH IP_DIRS N_IP_DIRS)
if(NOT N_IP_DIRS EQUAL 1)
    string(REPLACE ";" "\n  " IP_DIRS_TEXT "${IP_DIRS}")
    message(FATAL_ERROR
        "Expected exactly one hls_log_norm_v*/src under ${EXPORT_ROOT}, found ${N_IP_DIRS}:\n  ${IP_DIRS_TEXT}\n"
        "Delete the stale export folder(s) and re-run.")
endif()

get_filename_component(IP_VERSION_DIR "${IP_DIRS}" DIRECTORY)
get_filename_component(IP_VERSION "${IP_VERSION_DIR}" NAME)

if(MODE STREQUAL "sync")
    file(MAKE_DIRECTORY "${VENDOR_DIR}")
    foreach(F ${DRIVER_FILES})
        file(COPY "${IP_DIRS}/${F}" DESTINATION "${VENDOR_DIR}")
    endforeach()

    # Banner line of the header records the Vitis version that generated it.
    file(STRINGS "${IP_DIRS}/xhls_log_norm.h" VITIS_BANNER REGEX "Vitis HLS" LIMIT_COUNT 1)
    file(WRITE "${VENDOR_DIR}/vitis_driver.stamp"
        "ip_version=${IP_VERSION}\n"
        "banner=${VITIS_BANNER}\n")
    message(STATUS "Vitis driver synced from ${IP_VERSION} into ${VENDOR_DIR}")

elseif(MODE STREQUAL "check")
    foreach(F ${DRIVER_FILES})
        set(VENDORED "${VENDOR_DIR}/${F}")
        if(NOT EXISTS "${VENDORED}")
            message(FATAL_ERROR "${VENDORED} is missing. Run: cmake --build . --target sync_vitis_driver")
        endif()
        execute_process(COMMAND ${CMAKE_COMMAND} -E compare_files "${IP_DIRS}/${F}" "${VENDORED}"
            RESULT_VARIABLE DIFFERS OUTPUT_QUIET ERROR_QUIET)
        if(DIFFERS)
            message(FATAL_ERROR
                "${F} differs from the ${IP_VERSION} export. Run: cmake --build . --target sync_vitis_driver")
        endif()
    endforeach()
    message(STATUS "Vitis driver matches export ${IP_VERSION}")

else()
    message(FATAL_ERROR "Unknown MODE '${MODE}' (expected sync or check)")
endif()
