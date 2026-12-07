# ----------------------------------------------------------------------
#
# Copyright (C) 2024 - 2025 by the Vulpes authors. This file is part of Vulpes.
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

# Tries to find an install of the GNU multiple precision library
#
# Once done this will define GMP_FOUND - BOOL: System has the GMP library
# installed GMP_INCLUDE_DIRS - LIST:The GMP include directories GMP_C_LIBRARIES
# - LIST:The libraries needed to use GMP via it's C interface GMP_CXX_LIBRARIES
# - LIST:The libraries needed to use GMP via it's C++ interface

include(FindPackageHandleStandardArgs)

# Try to find libraries
find_library(
  GMP_C_LIBRARIES
  NAMES gmp
  DOC "GMP C libraries")
find_library(
  GMP_CXX_LIBRARIES
  NAMES gmpxx
  DOC "GMP C++ libraries")

# Try to find headers
find_path(
  GMP_C_INCLUDES
  NAMES gmp.h
  DOC "GMP C header")

find_path(
  GMP_CXX_INCLUDES
  NAMES gmpxx.h
  DOC "GMP C++ header")

# Handle QUIET and REQUIRED and check the necessary variables were set and if so
# set ``GMP_FOUND``
find_package_handle_standard_args(
  GMP REQUIRED_VARS GMP_C_LIBRARIES GMP_C_INCLUDES GMP_CXX_LIBRARIES
                    GMP_CXX_INCLUDES)

if(GMP_FOUND)
  set(GMP_INCLUDE_DIRS "${GMP_C_INCLUDES}" "${GMP_CXX_INCLUDES}")
  set(GMP_LIBRARIES "${GMP_C_LIBRARIES}" "${GMP_CXX_LIBRARIES}")

  if(NOT TARGET GMP::GMP)
    add_library(GMP::GMP UNKNOWN IMPORTED)
    set_target_properties(GMP::GMP PROPERTIES INTERFACE_LINK_OPTIONS
                                              "-lgmp;-lgmpxx")
  endif()
endif()
