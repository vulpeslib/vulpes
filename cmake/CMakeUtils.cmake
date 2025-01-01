# ----------------------------------------------------------------------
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
# ----------------------------------------------------------------------

# Author: Matteo Caldana <matteo.caldana@polimi.it>

function(
  vulpes_find_component
  Prefix
  DirVar
  IncSuffixes
  Header
  LibSuffixes
  Lib)

  if(Lib)
    if(${DirVar} OR EnvDirVar)
      find_library(
        ${Prefix}_LIBRARY ${Lib}
        HINTS ${${DirVar}} ENV ${DirVar}
        PATH_SUFFIXES ${LibSuffixes}
        NO_DEFAULT_PATH)
    endif()
    find_library(${Prefix}_LIBRARY ${Lib} PATH_SUFFIXES ${LibSuffixes})
  endif()

  if(Header)
    if(${DirVar} OR EnvDirVar)
      find_path(
        ${Prefix}_INCLUDE_DIR ${Header}
        HINTS ${${DirVar}} ENV ${DirVar}
        PATH_SUFFIXES ${IncSuffixes}
        NO_DEFAULT_PATH)
    endif()
    find_path(${Prefix}_INCLUDE_DIR ${Header} PATH_SUFFIXES ${IncSuffixes})
  endif()

endfunction(vulpes_find_component)

function(
  vulpes_find_package
  Name
  Prefix
  DirVar
  IncSuffixes
  Header
  LibSuffixes
  Lib)

  if(${Prefix}_FOUND)
    return()
  elseif(${Prefix}_INCLUDE_DIRS OR ${Prefix}_LIBRARIES)
    set(${Prefix}_FOUND
        TRUE
        CACHE BOOL "${Name} was found." FORCE)
    return()
  endif()

  set(EnvDirVar "$ENV{${DirVar}}")

  vulpes_find_component("${Prefix}" "${DirVar}" "${IncSuffixes}" "${Header}"
                        "${LibSuffixes}" "${Lib}")

  if(((NOT Lib) OR ${Prefix}_LIBRARY) AND ((NOT Header) OR ${Prefix}_INCLUDE_DIR
                                          ))
    set(Found TRUE)
  else()
    set(Found FALSE)
  endif()
  set(${Prefix}_LIBRARIES ${${Prefix}_LIBRARY})
  set(${Prefix}_INCLUDE_DIRS ${${Prefix}_INCLUDE_DIR})

  include(FindPackageHandleStandardArgs)
  find_package_handle_standard_args(
    ${Name} " *** ${Name} not found. Please set ${DirVar}." ${Prefix}_LIBRARIES
    ${Prefix}_INCLUDE_DIRS)

  string(TOUPPER ${Name} UName)
  if(${UName}_FOUND)
    set(${Prefix}_LIBRARIES
        ${${Prefix}_LIBRARIES}
        CACHE STRING "" FORCE)
    set(${Prefix}_INCLUDE_DIRS
        ${${Prefix}_INCLUDE_DIRS}
        CACHE STRING "" FORCE)
    set(${Prefix}_FOUND
        TRUE
        CACHE BOOL "${Name} was found." FORCE)
  endif()

endfunction(vulpes_find_package)
