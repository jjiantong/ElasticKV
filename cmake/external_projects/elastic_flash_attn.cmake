# elastic FlashAttention requires VLLM_GPU_ARCHES to contain the set of target
# arches in the CMake syntax (75-real, 89-virtual, etc), since we clear the
# arches in the CUDA case (and instead set the gencodes on a per file basis)
# we need to manually set VLLM_GPU_ARCHES here.
if(VLLM_GPU_LANG STREQUAL "CUDA")
  foreach(_ARCH ${CUDA_ARCHS})
    string(REPLACE "." "" _ARCH "${_ARCH}")
    list(APPEND VLLM_GPU_ARCHES "${_ARCH}-real")
  endforeach()
endif()

#
# Build elastic FlashAttention from the in-tree copied source.
#
# IMPORTANT: This uses the same CMake macros/functions style as vLLM and
# vllm-flash-attn. Keep the original vllm-flash-attn include last in the root
# CMakeLists.txt so its existing ordering assumptions remain unchanged.
#
# The elastic-flash-attn install rules are nested under vllm to make sure the
# library gets installed in the correct place.
# To only install elastic-flash-attn, use --component _elastic_fa2_C (for FA2)
# or --component _elastic_fa3_C (for FA3).
# If no component is specified, elastic-flash-attn is still installed.

set(ELASTIC_FLASH_ATTN_SRC_DIR
    ${CMAKE_SOURCE_DIR}/elastickv_attn/elastic-flash-attention)

FetchContent_Declare(
        elastic-flash-attn
        SOURCE_DIR ${ELASTIC_FLASH_ATTN_SRC_DIR}
        BINARY_DIR ${CMAKE_BINARY_DIR}/elastic-flash-attn
)

# Ensure the vllm/elastic_flash_attn directory exists before installation
install(CODE "file(MAKE_DIRECTORY \"\${CMAKE_INSTALL_PREFIX}/vllm/elastic_flash_attn\")" ALL_COMPONENTS)

# Make sure elastic-flash-attn install rules are nested under vllm/
# This is here to support installing all components under the same prefix with
# cmake --install. setup.py installs every component separately but uses the
# same prefix for all. ALL_COMPONENTS is used to avoid duplication for FA2 and
# FA3, and these statements don't hurt when installing neither component.
install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY FALSE)" ALL_COMPONENTS)
install(CODE "set(OLD_CMAKE_INSTALL_PREFIX \"\${CMAKE_INSTALL_PREFIX}\")" ALL_COMPONENTS)
install(CODE "set(CMAKE_INSTALL_PREFIX \"\${CMAKE_INSTALL_PREFIX}/vllm/\")" ALL_COMPONENTS)

# Fetch the elastic-flash-attn library
FetchContent_MakeAvailable(elastic-flash-attn)
message(STATUS "elastic-flash-attn is available at ${elastic-flash-attn_SOURCE_DIR}")

# Restore the install prefix
install(CODE "set(CMAKE_INSTALL_PREFIX \"\${OLD_CMAKE_INSTALL_PREFIX}\")" ALL_COMPONENTS)
install(CODE "set(CMAKE_INSTALL_LOCAL_ONLY TRUE)" ALL_COMPONENTS)

# Copy over the elastic-flash-attn python files (duplicated for fa2 and fa3,
# in case only one is built, in the case both are built redundant work is done)
install(
  DIRECTORY ${elastic-flash-attn_SOURCE_DIR}/elastic_flash_attn/
  DESTINATION vllm/elastic_flash_attn
  COMPONENT _elastic_fa2_C
  FILES_MATCHING PATTERN "*.py"
)

install(
  DIRECTORY ${elastic-flash-attn_SOURCE_DIR}/elastic_flash_attn/
  DESTINATION vllm/elastic_flash_attn
  COMPONENT _elastic_fa3_C
  FILES_MATCHING PATTERN "*.py"
)
