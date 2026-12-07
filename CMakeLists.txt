# ----------------------------------------------------------------------
#
# Copyright (C) 2024 - 2026 by the Vulpes authors. This file is part of Vulpes.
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
# ----------------------------------------------------------------------

# Author: Matteo Caldana <matteo.caldana@polimi.it>
# Author: Nicola De March <nicola.demarch@polimi.it>
# Author: Pedro Peixoto <ppeixoto@usp.br>
# Author: Francesco Rosnati <francesco.rosnati@polimi.it>

# WARNING: The container environments and MPI test commands assume Open MPI;
# using another MPI implementation requires adapting the launcher options.

cmake_minimum_required(VERSION 3.20 FATAL_ERROR)

# load library version
file(READ "VERSION.vulpes" PROJECT_VERSION)
string(REGEX MATCH "([0-9]+\\.[0-9]+\\.[0-9]+)" VERSION_MATCH
             ${PROJECT_VERSION})

# set project basic info
project(
  vulpes
  VERSION ${VERSION_MATCH}
  DESCRIPTION "Versatile and parallel compUtational Library for high-order discontinuous Polytopal Element Simulations"
  HOMEPAGE_URL "https://github.com/vulpeslib/vulpes"
  LANGUAGES CXX)

# Specify the directory where CMake should look for custom modules
set(CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/cmake" ${CMAKE_MODULE_PATH})
include(LibTorch)

# Set standards and flags
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

enable_language(C)

if(CMAKE_BUILD_TYPE STREQUAL "")
  message("CMAKE_BUILD_TYPE Not specified, defaulting to Debug")
  set(CMAKE_BUILD_TYPE "Debug")
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

# Find the GMP library
find_package(GMP REQUIRED)
# Find the MPI library
find_package(MPI REQUIRED)
# Find ParMETIS giving higher priority to installation in local path because on
# cluster we prefer the manual installation
find_path(
  SCOTCHPARMETIS_INCLUDE_DIR
  NAMES parmetis.h
  HINTS $ENV{HOME}/local /usr/include /usr/local/include ${CMAKE_PREFIX_PATH}
  PATH_SUFFIXES include scotch parmetis
  NO_DEFAULT_PATH)
find_library(
  SCOTCHPARMETIS_LIBRARY
  NAMES ptscotchparmetisv3
  HINTS $ENV{HOME}/local/lib /usr/lib /usr/local/lib ${CMAKE_PREFIX_PATH}/lib)
find_library(
  PTSCOTCH_LIBRARY
  NAMES ptscotch
  HINTS $ENV{HOME}/local/lib /usr/lib /usr/local/lib ${CMAKE_PREFIX_PATH}/lib)
find_library(
  SCOTCH_LIBRARY
  NAMES scotch
  HINTS $ENV{HOME}/local/lib /usr/lib /usr/local/lib ${CMAKE_PREFIX_PATH}/lib)

if(NOT SCOTCHPARMETIS_INCLUDE_DIR)
  message(FATAL_ERROR "Scotch/ParMETIS include directory not found.")
endif()
if(NOT SCOTCHPARMETIS_LIBRARY)
  message(FATAL_ERROR "Scotch/ParMETIS library (ptscotchparmetisv3) not found.")
endif()
if(NOT PTSCOTCH_LIBRARY)
  message(FATAL_ERROR "PT-Scotch library not found.")
endif()
if(NOT SCOTCH_LIBRARY)
  message(FATAL_ERROR "Scotch library not found. ")
endif()

message("-- Found Scotch/ParMETIS:")
message("--  Includes: ${SCOTCHPARMETIS_INCLUDE_DIR}")
message(
  "--  Libraries: ${SCOTCHPARMETIS_LIBRARY} ${PTSCOTCH_LIBRARY} ${SCOTCH_LIBRARY}"
)

# Find PETSc
find_package(PETSc REQUIRED)
if(NOT ${PETSC_FOUND})
  message(FATAL_ERROR "PETSC_FOUND is ${PETSC_FOUND}")
endif()

# Find HDF5
find_package(HDF5 REQUIRED COMPONENTS C CXX HL) # o solo C CXX se non usi
                                                # high-level API
if(NOT HDF5_FOUND)
  message(FATAL_ERROR "HDF5 not found.")
endif()
message(STATUS "HDF5 include: ${HDF5_INCLUDE_DIRS}")
message(STATUS "HDF5 libs: ${HDF5_LIBRARIES}")

# Recusively add files in "vulpes"
file(GLOB_RECURSE VULPES_SOURCES "${CMAKE_SOURCE_DIR}/vulpes/*.cpp")
file(GLOB_RECURSE VULPES_HEADERS "${CMAKE_SOURCE_DIR}/vulpes/*.hpp")

# Add voro++ as source
file(GLOB_RECURSE VORO3D_SOURCES
     "${CMAKE_SOURCE_DIR}/thirdparty/voronoi/src/*.cc")
file(GLOB_RECURSE VORO3D_HEADERS
     "${CMAKE_SOURCE_DIR}/thirdparty/voronoi/src/*.hh")
file(GLOB_RECURSE VORO2D_SOURCES
     "${CMAKE_SOURCE_DIR}/thirdparty/voronoi/2d/src/*.cc")
file(GLOB_RECURSE VORO2D_HEADERS
     "${CMAKE_SOURCE_DIR}/thirdparty/voronoi/2d/src/*.hh")

list(APPEND VULPES_SOURCES ${VORO3D_SOURCES})
list(APPEND VULPES_SOURCES ${VORO2D_SOURCES})
list(APPEND VULPES_HEADERS ${VORO3D_HEADERS})
list(APPEND VULPES_HEADERS ${VORO2D_HEADERS})

set(VORO_INCLUDE_DIRS "${CMAKE_SOURCE_DIR}/thirdparty/voronoi/src/"
                      "${CMAKE_SOURCE_DIR}/thirdparty/voronoi/2d/src/")

# Add qhull: not used by the code, uncomment the block below to build it
# set(libqhullr_HEADERS
#     thirdparty/qhull/src/libqhull_r/libqhull_r.h
#     thirdparty/qhull/src/libqhull_r/geom_r.h
#     thirdparty/qhull/src/libqhull_r/io_r.h
#     thirdparty/qhull/src/libqhull_r/mem_r.h
#     thirdparty/qhull/src/libqhull_r/merge_r.h
#     thirdparty/qhull/src/libqhull_r/poly_r.h
#     thirdparty/qhull/src/libqhull_r/qhull_ra.h
#     thirdparty/qhull/src/libqhull_r/qset_r.h
#     thirdparty/qhull/src/libqhull_r/random_r.h
#     thirdparty/qhull/src/libqhull_r/stat_r.h
#     thirdparty/qhull/src/libqhull_r/user_r.h)
# set(libqhullr_SOURCES
#     thirdparty/qhull/src/libqhull_r/global_r.c
#     thirdparty/qhull/src/libqhull_r/stat_r.c
#     thirdparty/qhull/src/libqhull_r/geom2_r.c
#     thirdparty/qhull/src/libqhull_r/poly2_r.c
#     thirdparty/qhull/src/libqhull_r/merge_r.c
#     thirdparty/qhull/src/libqhull_r/libqhull_r.c
#     thirdparty/qhull/src/libqhull_r/geom_r.c
#     thirdparty/qhull/src/libqhull_r/poly_r.c
#     thirdparty/qhull/src/libqhull_r/qset_r.c
#     thirdparty/qhull/src/libqhull_r/mem_r.c
#     thirdparty/qhull/src/libqhull_r/random_r.c
#     thirdparty/qhull/src/libqhull_r/usermem_r.c
#     thirdparty/qhull/src/libqhull_r/userprintf_r.c
#     thirdparty/qhull/src/libqhull_r/io_r.c
#     thirdparty/qhull/src/libqhull_r/user_r.c
#     thirdparty/qhull/src/libqhull_r/accessors_r.c
#     thirdparty/qhull/src/libqhull_r/rboxlib_r.c
#     thirdparty/qhull/src/libqhull_r/userprintf_rbox_r.c
#     ${libqhullr_HEADERS})
# list(APPEND VULPES_SOURCES ${libqhullr_SOURCES})
# list(APPEND VULPES_HEADERS ${libqhullr_HEADERS})

# Add triangle as source
list(APPEND VULPES_SOURCES
     "${CMAKE_SOURCE_DIR}/thirdparty/triangle/triangle.cpp")
list(APPEND VULPES_HEADERS "${CMAKE_SOURCE_DIR}/thirdparty/triangle/triangle.h")
set(TRIANGLE_INCLUDE_DIRS "${CMAKE_SOURCE_DIR}/thirdparty/triangle/")
add_compile_options(-DTRILIBRARY -DANSI_DECLARATORS)

# Add TetGen as source
list(APPEND VULPES_SOURCES "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/tetgen.cxx"
     "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/predicates.cxx")
list(APPEND VULPES_HEADERS "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/tetgen.h")
set(TETGEN_INCLUDE_DIRS "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/")
add_compile_options(-DTETLIBRARY)

# include Eigen
add_subdirectory(thirdparty/eigen)

# find VTK
find_package(
  VTK REQUIRED HINTS $ENV{HOME}/vtk/build ${CMAKE_PREFIX_PATH}
  COMPONENTS CommonCore
             CommonDataModel
             CommonExecutionModel
             CommonMath
             CommonMisc
             CommonTransforms
             FiltersCore
             IOCore
             IOGeometry
             IOLegacy
             IOParallel
             IOParallelXML
             IOXML
             ParallelCore
             ParallelMPI)
message(STATUS "VTK Include Dirs: ${VTK_INCLUDE_DIRS}")
message(STATUS "VTK Libraries: ${VTK_LIBRARIES}")

# Find Boost
if(POLICY CMP0167)
  cmake_policy(SET CMP0167 NEW)
endif()
find_package(Boost 1.83.0 HINTS $ENV{HOME}/boost ${CMAKE_PREFIX_PATH}
             COMPONENTS serialization)
message(STATUS "Boost Include Dirs: ${Boost_INCLUDE_DIRS}")
message(STATUS "Boost Libraries: ${Boost_LIBRARIES}")

# Find torch
download_and_find_libtorch()
message(STATUS "Torch Include Dirs: ${TORCH_INCLUDE_DIRS}")
message(STATUS "Torch Libraries: ${TORCH_LIBRARIES}")

# Find nlohmann json
set(NLOHMANN_JSON_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/json/single_include)

# Add mathpresso library
set(ASMJIT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/asmjit)
set(MATHPRESSO_STATIC TRUE)
set(MATHPRESSO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mathpresso)
add_subdirectory(${MATHPRESSO_DIR})
set(MATHPRESSO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/mathpresso)
set(MATHPRESSO_INCLUDE_DIRS ${MATHPRESSO_DIR}/src)

# Set the Vulpes library sources
add_library(${CMAKE_PROJECT_NAME} SHARED ${VULPES_HEADERS} ${VULPES_SOURCES})
target_include_directories(
  ${CMAKE_PROJECT_NAME}
  PUBLIC ${CMAKE_SOURCE_DIR}
         ${MPI_INCLUDE_PATH}
         ${VORO_INCLUDE_DIRS}
         ${GMP_INCLUDE_DIRS}
         ${VTK_INCLUDE_DIRS}
         ${TRIANGLE_INCLUDE_DIRS}
         ${TETGEN_INCLUDE_DIRS}
         ${PETSC_INCLUDES}
         ${SCOTCHPARMETIS_INCLUDE_DIR}
         ${Boost_INCLUDE_DIRS}
         ${NLOHMANN_JSON_INCLUDE_DIRS}
         ${MATHPRESSO_INCLUDE_DIRS}
         ${TORCH_INCLUDE_DIRS}
         ${HDF5_INCLUDE_DIRS})

# Define debug macro: variable VULPES_DEBUG is defined only in Debug mode ->
# usefull for assertions and extra checks that can slow down the code in Release
# mode
target_compile_definitions(${CMAKE_PROJECT_NAME}
                           PUBLIC $<$<CONFIG:Debug>:VULPES_DEBUG>
                           PUBLIC VULPES_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

set_target_properties(${CMAKE_PROJECT_NAME} PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(
  ${CMAKE_PROJECT_NAME}
  MPI::MPI_CXX
  Eigen3::Eigen
  ${GMP_LIBRARIES}
  ${VTK_LIBRARIES}
  ${PETSC_LIBRARIES}
  ${SCOTCHPARMETIS_LIBRARY}
  ${PTSCOTCH_LIBRARY}
  ${SCOTCH_LIBRARY}
  mathpresso
  ${TORCH_LIBRARIES}
  HDF5::HDF5)

# Update compile flags. The library target already exists, so it gets the
# warning options explicitly; bundled third-party sources are not checked.
add_compile_options(-Wall -Wextra -Wpedantic)
target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE -Wall -Wextra -Wpedantic)
set_source_files_properties(
  ${VORO3D_SOURCES} ${VORO2D_SOURCES} ${libqhullr_SOURCES}
  "${CMAKE_SOURCE_DIR}/thirdparty/triangle/triangle.cpp"
  "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/tetgen.cxx"
  "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/predicates.cxx"
  PROPERTIES COMPILE_OPTIONS -w)

# check options
if(DEFINED Coverage AND Coverage)
  message("-- Adding coverage flags")
  target_compile_options(${CMAKE_PROJECT_NAME} PUBLIC -fprofile-arcs
                                                      -ftest-coverage)
  target_link_options(${CMAKE_PROJECT_NAME} PUBLIC -lgcov --coverage)
endif()
if(DEFINED Asan AND Asan)
  message("-- Adding Asan memory check")
  target_compile_options(${CMAKE_PROJECT_NAME} PUBLIC -fsanitize=address)
  target_link_options(${CMAKE_PROJECT_NAME} PUBLIC -fsanitize=address)
endif()
if(DEFINED NDebug AND NDebug)
  message("-- Adding NDEBUG macro variable")
  add_compile_options(-DNDEBUG)
  target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE -DNDEBUG)
endif()
if(DEFINED NProfile AND NProfile)
  message("-- Adding NPROFILE macro variable")
  add_compile_options(-DNPROFILE)
  target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE -DNPROFILE)
endif()
if(DEFINED Native AND Native)
  message("-- Adding aggressive optimization")
  add_compile_options(-march=native -DNDEBUG -funroll-all-loops)
  target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE -march=native -DNDEBUG
                                                       -funroll-all-loops)
  # the exact arithmetic predicates of Triangle and TetGen need unfused
  # floating-point operations
  set_property(
    SOURCE "${CMAKE_SOURCE_DIR}/thirdparty/triangle/triangle.cpp"
           "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/tetgen.cxx"
           "${CMAKE_SOURCE_DIR}/thirdparty/tetgen/predicates.cxx"
    APPEND
    PROPERTY COMPILE_OPTIONS -ffp-contract=off)
endif()
if(DEFINED WError AND WError)
  message("-- Adding Warnings as Errors")
  add_compile_options(-Werror)
  target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE -Werror)
endif()

# update default options
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  target_compile_options(${CMAKE_PROJECT_NAME} PRIVATE -g)
  target_link_options(${CMAKE_PROJECT_NAME} PRIVATE -g)
endif()

# add GTest
add_subdirectory(thirdparty/googletest)
enable_testing()
include_directories(${gtest_SOURCE_DIR}/include ${gtest_SOURCE_DIR})

# Group executables by source directory and each of its parent directories.
function(register_build_groups target source)
  file(RELATIVE_PATH rel "${CMAKE_SOURCE_DIR}" "${source}")
  get_filename_component(dir "${rel}" DIRECTORY)
  while(dir)
    string(REPLACE "/" "_" group "${dir}")
    # The target name 'test' is reserved by CTest.
    if(group STREQUAL "test")
      set(group "tests")
    endif()
    if(TARGET "${group}")
      get_target_property(group_dir "${group}" VULPES_BUILD_GROUP_DIRECTORY)
      if(NOT "${group_dir}" STREQUAL "${dir}")
        message(FATAL_ERROR "Build group '${group}' for '${dir}' conflicts with an existing target or directory")
      endif()
    else()
      add_custom_target("${group}")
      set_property(TARGET "${group}" PROPERTY VULPES_BUILD_GROUP_DIRECTORY "${dir}")
    endif()
    add_dependencies("${group}" "${target}")
    get_filename_component(dir "${dir}" DIRECTORY)
  endwhile()
endfunction()

# Helper function for test configuration
function(configure_test_target TARGET_NAME SOURCE_FILES)
  add_executable(${TARGET_NAME} ${SOURCE_FILES})
  target_compile_definitions(
    ${TARGET_NAME}
    PRIVATE VULPES_TEST_OUTPUT_DIR="${CMAKE_BINARY_DIR}/test_output")
  target_include_directories(
    ${TARGET_NAME}
    PUBLIC ${CMAKE_SOURCE_DIR}
           ${GMP_INCLUDE_DIRS}
           ${VTK_INCLUDE_DIRS}
           ${GTEST_INCLUDE_DIRS}
           ${MPI_INCLUDE_PATH}
           ${PETSC_INCLUDES}
           ${SCOTCHPARMETIS_INCLUDE_DIR}
           ${Boost_INCLUDE_DIRS}
           ${NLOHMANN_JSON_INCLUDE_DIRS}
           ${HDF5_INCLUDE_DIRS})
  target_link_libraries(
    ${TARGET_NAME}
    PRIVATE gtest
            gtest_main
            ${PROJECT_NAME}
            Eigen3::Eigen
            ${GMP_LIBRARIES}
            ${VTK_LIBRARIES}
            MPI::MPI_CXX
            ${SCOTCHPARMETIS_LIBRARY}
            ${PTSCOTCH_LIBRARY}
            ${SCOTCH_LIBRARY}
            ${PETSC_LIBRARIES}
            Boost::serialization
            HDF5::HDF5)
endfunction()

# Serial tests
file(GLOB_RECURSE SERIAL_TEST_SOURCES "${CMAKE_SOURCE_DIR}/test/serial/*.cpp")
# Create a dedicated test binary directory
set(TEST_BINARY_DIR "${CMAKE_BINARY_DIR}/tests")
file(MAKE_DIRECTORY ${TEST_BINARY_DIR})
foreach(TEST_SOURCE ${SERIAL_TEST_SOURCES})
  get_filename_component(TEST_NAME ${TEST_SOURCE} NAME_WE)
  configure_test_target(${TEST_NAME} ${TEST_SOURCE})
  register_build_groups(${TEST_NAME} "${TEST_SOURCE}")
  # Set output directory for all test executables
  set_target_properties(
    ${TEST_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${TEST_BINARY_DIR}"
               RUNTIME_OUTPUT_DIRECTORY_DEBUG "${TEST_BINARY_DIR}"
               RUNTIME_OUTPUT_DIRECTORY_RELEASE "${TEST_BINARY_DIR}")
  add_test(NAME ${TEST_NAME}
           COMMAND ${TEST_NAME} --gtest_output=xml:${TEST_NAME}_results.xml)
endforeach()

# Parallel tests
file(GLOB_RECURSE SERIAL_TEST_SOURCES "${CMAKE_SOURCE_DIR}/test/parallel/*.cpp")
# Create a dedicated test binary directory
set(MPI_TEST_BINARY_DIR "${CMAKE_BINARY_DIR}/mpi_tests")
file(MAKE_DIRECTORY ${MPI_TEST_BINARY_DIR})
foreach(TEST_SOURCE ${SERIAL_TEST_SOURCES})
  get_filename_component(TEST_NAME ${TEST_SOURCE} NAME_WE)
  set(TEST_NAME "mpi_${TEST_NAME}")
  configure_test_target(${TEST_NAME} ${TEST_SOURCE})
  register_build_groups(${TEST_NAME} "${TEST_SOURCE}")
  if(MPI_COMPILE_FLAGS)
    set_target_properties(${TEST_NAME} PROPERTIES COMPILE_FLAGS
                                                  "${MPI_COMPILE_FLAGS}")
  endif()
  if(MPI_LINK_FLAGS)
    set_target_properties(${TEST_NAME} PROPERTIES LINK_FLAGS
                                                  "${MPI_LINK_FLAGS}")
  endif()
  # Set output directory for all test executables
  set_target_properties(
    ${TEST_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${MPI_TEST_BINARY_DIR}"
               RUNTIME_OUTPUT_DIRECTORY_DEBUG "${MPI_TEST_BINARY_DIR}"
               RUNTIME_OUTPUT_DIRECTORY_RELEASE "${MPI_TEST_BINARY_DIR}")

  if(TEST_NAME STREQUAL "mpi_test_mpi_assembly" OR
     TEST_NAME STREQUAL "mpi_test_mpi_assembly_blocked")
    add_test(
      NAME ${TEST_NAME}_1rank
      COMMAND ${MPIEXEC_EXECUTABLE} --allow-run-as-root --oversubscribe
              ${MPIEXEC_NUMPROC_FLAG} 1 $<TARGET_FILE:${TEST_NAME}>)
  endif()

  # pvtu-output tests all require exactly 2 ranks; matched by prefix so new
  # test/parallel/geometry/test_pvtu_*.cpp files register automatically.
  # The other 2-rank tests are listed explicitly.
  if(TEST_NAME MATCHES "^mpi_test_pvtu" OR
    TEST_NAME STREQUAL "mpi_test_ghost_vector" OR
    TEST_NAME STREQUAL "mpi_test_mesh_tag" OR
    TEST_NAME STREQUAL "mpi_test_dae_imex" OR
    TEST_NAME STREQUAL "mpi_test_mpi_assembly" OR
    TEST_NAME STREQUAL "mpi_test_mpi_assembly_blocked")
    add_test(
      NAME ${TEST_NAME}
      COMMAND ${MPIEXEC_EXECUTABLE} --allow-run-as-root --oversubscribe
              ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:${TEST_NAME}>
    )
  endif()
endforeach()

# mpi_test_pvtu_solution_output reads the solution file written by the
# serial test_vtu_solution_output, so it must run after it regardless of
# ctest scheduling/parallelism.
set_tests_properties(
  mpi_test_pvtu_solution_output PROPERTIES DEPENDS test_vtu_solution_output)

# Helper function for example configuration
function(configure_example_target TARGET_NAME SOURCE_FILES)
  add_executable(${TARGET_NAME} ${SOURCE_FILES})
  target_include_directories(
    ${TARGET_NAME}
    PUBLIC ${CMAKE_SOURCE_DIR}
           ${GMP_INCLUDE_DIRS}
           ${MPI_INCLUDE_PATH}
           ${VTK_INCLUDE_DIRS}
           ${GTEST_INCLUDE_DIRS}
           ${PETSC_INCLUDES}
           ${SCOTCHPARMETIS_INCLUDE_DIR}
           ${Boost_INCLUDE_DIRS}
           ${NLOHMANN_JSON_INCLUDE_DIRS}
           ${HDF5_INCLUDE_DIRS})
  target_link_libraries(
    ${TARGET_NAME}
    PRIVATE ${PROJECT_NAME}
            Eigen3::Eigen
            ${GMP_LIBRARIES}
            ${VTK_LIBRARIES}
            MPI::MPI_CXX
            ${SCOTCHPARMETIS_LIBRARY}
            ${PTSCOTCH_LIBRARY}
            ${SCOTCH_LIBRARY}
            ${PETSC_LIBRARIES}
            ${TORCH_LIBRARIES}
            Boost::serialization
            HDF5::HDF5)
endfunction()

# Examples
file(GLOB_RECURSE EXAMPLE_SOURCES "${CMAKE_SOURCE_DIR}/examples/*.cpp")
foreach(EXAMPLE_SOURCE ${EXAMPLE_SOURCES})
  get_filename_component(EXAMPLE_NAME ${EXAMPLE_SOURCE} NAME_WE)
  configure_example_target(${EXAMPLE_NAME} ${EXAMPLE_SOURCE})
  register_build_groups(${EXAMPLE_NAME} "${EXAMPLE_SOURCE}")
endforeach()
