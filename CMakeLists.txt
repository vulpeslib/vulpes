# TODO: add copyright

cmake_minimum_required(VERSION 3.28 FATAL_ERROR)

# load library version
file(READ "VERSION" PROJECT_VERSION)
string(REGEX MATCH "([0-9]+\\.[0-9]+\\.[0-9]+)" VERSION_MATCH
             ${PROJECT_VERSION})

# set project basic info
project(
  vulpes
  VERSION ${VERSION_MATCH}
  DESCRIPTION "Virtual and Polytopal Elements Method Library"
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
