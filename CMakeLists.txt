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

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# the most basic library
add_library(${CMAKE_PROJECT_NAME} SHARED vulpes/quadrature/gauss.hpp)
target_include_directories(${CMAKE_PROJECT_NAME} PUBLIC vulpes)
set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)

# TODO: add compile flags for Release/Debug
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(CMAKE_CXX_FLAGS -Wall -Wextra -Wpedantic)
  set(CMAKE_CXX_FLAGS --coverage)
endif()

# add GTest
add_subdirectory(thirdparty/googletest)
enable_testing()
include_directories(${gtest_SOURCE_DIR}/include ${gtest_SOURCE_DIR})

# discover tests
set(CMAKE_TESTS_TARGET vulpes_tests)
add_executable(${CMAKE_TESTS_TARGET} test/quadrature/test_gauss.cpp)
target_include_directories(${CMAKE_TESTS_TARGET} PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(${CMAKE_TESTS_TARGET} gtest gtest_main
                      ${CMAKE_PROJECT_NAME})
include(GoogleTest)
gtest_discover_tests(${CMAKE_TESTS_TARGET})
