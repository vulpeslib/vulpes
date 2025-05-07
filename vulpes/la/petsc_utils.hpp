// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_LA_PETSC_UTILS_HPP_
#define VULPES_LA_PETSC_UTILS_HPP_

#include <petscsys.h>

#include <string>

#include "vulpes/utils/mpi_wrappers.hpp"

#define PetscCallAbortWorld(...)                   \
  do {                                             \
    PetscCallAbort(PETSC_COMM_WORLD, __VA_ARGS__); \
  } while (0)

namespace vulpes {
namespace la {

/**
 * Set an option in the global PETSc database. This function just wraps
 * PetscOptionsSetValue and checks the error return value.
 */
inline void setPETScOptionValue(
    const std::string& name, const std::string& value) {
  PetscCallAbortWorld(
      PetscOptionsSetValue(nullptr, name.c_str(), value.c_str()));
}

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_PETSC_UTILS_HPP_
