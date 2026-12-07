# ----------------------------------------------------------------------
#
# Copyright (C) 2024 - 2026 by the Vulpes authors.
# This file is part of Vulpes.
#
# Vulpes is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Vulpes is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
#
# ----------------------------------------------------------------------

function(download_and_find_libtorch)
  # Define where to download/extract LibTorch
  set(LIBTORCH_DIR "${CMAKE_BINARY_DIR}/libtorch")
  set(LIBTORCH_ARCHIVE "${CMAKE_BINARY_DIR}/libtorch.zip")
  set(LIBTORCH_BASE_URL "https://download.pytorch.org/libtorch/cpu/libtorch")
  set(LIBTORCH_VERSION_URL "-cxx11-abi-shared-with-deps-2.6.0%2Bcpu.zip")
  set(LIBTORCH_URL "${LIBTORCH_BASE_URL}${LIBTORCH_VERSION_URL}")

  # Download and extract LibTorch if it is not already present.
  if(NOT EXISTS "${LIBTORCH_DIR}")
    message(STATUS "Downloading LibTorch from ${LIBTORCH_URL} ...")
    file(DOWNLOAD ${LIBTORCH_URL} ${LIBTORCH_ARCHIVE} SHOW_PROGRESS STATUS download_status)
    list(GET download_status 0 status_code)
    if(NOT status_code EQUAL 0)
      message(FATAL_ERROR "Error downloading LibTorch!")
    endif()

    message(STATUS "Extracting LibTorch...")
    # The archive is a zip file; use CMake's built-in command to unzip.
    execute_process(
      COMMAND ${CMAKE_COMMAND} -E tar xzf ${LIBTORCH_ARCHIVE}
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
      RESULT_VARIABLE tar_result)
    if(NOT tar_result EQUAL 0)
      message(FATAL_ERROR "Failed to extract LibTorch!")
    endif()
  endif()

  # Add the LibTorch directory to the CMake module path for find_package.
  set(CMAKE_PREFIX_PATH "${LIBTORCH_DIR}" ${CMAKE_PREFIX_PATH})

  # Find the Torch package.
  find_package(Torch REQUIRED)

  # Propagate Torch variables to the parent scope.
  set(TORCH_INCLUDE_DIRS
      ${TORCH_INCLUDE_DIRS}
      PARENT_SCOPE)
  set(TORCH_LIBRARIES
      ${TORCH_LIBRARIES}
      PARENT_SCOPE)
endfunction()
