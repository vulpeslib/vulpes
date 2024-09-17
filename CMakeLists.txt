# ------------------------------------------------------------------------------
#
# Copyright (C) 2024 - 2024 by the Vulpes authors. This file is part of Vulpes.
#
# Vulpes is free software; you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# Vulpes is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE. See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License along with
# Vulpes. If not, see <http://www.gnu.org/licenses/>.
#
# ------------------------------------------------------------------------------

# Author: Matteo Caldana <matteo.caldana@polimi.it>

cmake_minimum_required(VERSION 3.28 FATAL_ERROR)

# load library version
file(READ "VERSION" PROJECT_VERSION)
string(REGEX MATCH "([0-9]+\\.[0-9]+\\.[0-9]+)" VERSION_MATCH
             ${PROJECT_VERSION})

# set project basic info
project(
  vulpes
  VERSION ${VERSION_MATCH}
  DESCRIPTION "Virtual and Discontinuous Polytopal Elements Method Library"
  HOMEPAGE_URL "https://github.com/vulpeslib/vulpes"
  LANGUAGES CXX)

# Specify the directory where CMake should look for custom modules
set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})

# Set standards and flags
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_BUILD_TYPE STREQUAL "")
    message("CMAKE_BUILD_TYPE Not specified, defaulting to Debug")
    set(CMAKE_BUILD_TYPE "Debug")
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# Find the GMP library
find_package(GMP REQUIRED)

# the most basic library
file(GLOB_RECURSE VULPES_SOURCES "${CMAKE_SOURCE_DIR}/vulpes/*.cpp")
file(GLOB_RECURSE VULPES_HEADERS "${CMAKE_SOURCE_DIR}/vulpes/*.hpp")
# build the include dirs
set(VULPES_INCLUDE_DIRS)
foreach(FILE_PATH IN LISTS VULPES_HEADERS)
    get_filename_component(DIR "${FILE_PATH}" DIRECTORY)
    list(APPEND VULPES_INCLUDE_DIRS "${DIR}")
endforeach()
list(REMOVE_DUPLICATES VULPES_INCLUDE_DIRS)

# include Eigen 
add_subdirectory(thirdparty/eigen)

add_library(${CMAKE_PROJECT_NAME} SHARED ${VULPES_HEADERS} ${VULPES_SOURCES})
target_include_directories(${CMAKE_PROJECT_NAME} PUBLIC ${CMAKE_SOURCE_DIR})
set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(${CMAKE_PROJECT_NAME} GMP::GMP Eigen3::Eigen)

# TODO: evaluate choices for flags for Release/Debug
add_compile_options(-Wall -Wextra -Wpedantic)
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_compile_options(-fprofile-arcs -ftest-coverage -fsanitize=address -g)
  add_link_options(-lgcov --coverage -fsanitize=address -g)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-march=native -ffast-math -DNDEBUG)
endif()

# add GTest
add_subdirectory(thirdparty/googletest)
enable_testing()
include_directories(${gtest_SOURCE_DIR}/include ${gtest_SOURCE_DIR})

# discover tests
set(CMAKE_TESTS_TARGET vulpes_tests)
file(GLOB_RECURSE VULPES_TEST_SOURCES "${CMAKE_SOURCE_DIR}/test/*.cpp")
add_executable(${CMAKE_TESTS_TARGET} ${VULPES_TEST_SOURCES})
target_include_directories(${CMAKE_TESTS_TARGET} PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(${CMAKE_TESTS_TARGET} gtest gtest_main
                      ${CMAKE_PROJECT_NAME} GMP::GMP Eigen3::Eigen)
include(GoogleTest)
gtest_discover_tests(${CMAKE_TESTS_TARGET})
