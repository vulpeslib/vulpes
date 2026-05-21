// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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

// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_DOF_COMPOSE_DECOMPOSE_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_DOF_COMPOSE_DECOMPOSE_HPP_

// ---------------------------------------------------------------------------
// DOF Compose / Decompose Utilities
// ---------------------------------------------------------------------------
//
// Utilities for converting between a blocked vector (block_size = NFields,
// used for vector DG problems) and a collection of NFields scalar vectors
// (block_size = 1, used by existing scalar diagnostics and export helpers).
//
// DOF layout assumed throughout (PETSc blocked vector convention):
//
//   blocked global index for scalar DOF i, component f  =  i * NFields + f
//
// For a mesh with n_scalar_dofs scalar DOFs and NFields components:
//   blocked_vec has size   n_scalar_dofs * NFields
//   scalar_vec[f] has size n_scalar_dofs
//
// Decompose:
//   blocked_vec  -->  { scalar_vec[0], scalar_vec[1], ..., scalar_vec[NFields-1] }
//
// Compose:
//   { scalar_vec[0], scalar_vec[1], ..., scalar_vec[NFields-1] }  -->  blocked_vec
//
// ---------------------------------------------------------------------------

#include <cassert>
#include <cstddef>
#include <vector>

#include <petscsys.h>

#include "vulpes/la/vector.hpp"

namespace utilities {

// ---------------------------------------------------------------------------
// decomposeComponent
//
// Extract scalar component f from a blocked vector (block_size = bs >= 1).
// Returns a new scalar la::Vector (block_size = 1) with n_scalar_dofs entries.
//
// @param blocked_vec  Source blocked vector.
// @param dof_handler  Scalar DofHandler (n_scalar_dofs = dof_handler.ndofs()).
// @param f            Component index in [0, block_size).
// ---------------------------------------------------------------------------
template <typename DofHandlerType>
inline vulpes::la::Vector decomposeComponent(
    const vulpes::la::Vector& blocked_vec,
    const DofHandlerType& dof_handler,
    std::size_t f) {
  const PetscInt bs = blocked_vec.getBlockSize();
  assert(static_cast<PetscInt>(f) < bs && "Component index out of range");

  const auto eigen_map = blocked_vec.toEigenMap();
  const PetscInt n_local_scalar =
      static_cast<PetscInt>(eigen_map.size()) / bs;

  vulpes::la::Vector comp(dof_handler);
  const auto range = comp.getOwnershipRange();
  const PetscInt first_dof = range[0];

  std::vector<PetscScalar> values(static_cast<std::size_t>(n_local_scalar));
  std::vector<PetscInt> indices(static_cast<std::size_t>(n_local_scalar));
  for (PetscInt i = 0; i < n_local_scalar; ++i) {
    values[static_cast<std::size_t>(i)] =
        eigen_map[i * bs + static_cast<PetscInt>(f)];
    indices[static_cast<std::size_t>(i)] = first_dof + i;
  }
  comp.insertValues(
      values.data(), indices.data(), n_local_scalar, INSERT_VALUES);
  comp.compress();
  return comp;
}

// ---------------------------------------------------------------------------
// decomposeAllComponents
//
// Extract all NFields scalar components from a blocked vector.
// Returns a std::vector of NFields scalar la::Vectors (block_size = 1).
//
// Template parameter NFields is checked at runtime against getBlockSize().
//
// @param blocked_vec  Source blocked vector (block_size must equal NFields).
// @param dof_handler  Scalar DofHandler.
// ---------------------------------------------------------------------------
template <std::size_t NFields, typename DofHandlerType>
inline std::vector<vulpes::la::Vector> decomposeAllComponents(
    const vulpes::la::Vector& blocked_vec,
    const DofHandlerType& dof_handler) {
  assert(
      blocked_vec.getBlockSize() == static_cast<PetscInt>(NFields) &&
      "blocked_vec block size must equal NFields");

  std::vector<vulpes::la::Vector> components;
  components.reserve(NFields);
  for (std::size_t f = 0; f < NFields; ++f) {
    components.push_back(decomposeComponent(blocked_vec, dof_handler, f));
  }
  return components;
}

// ---------------------------------------------------------------------------
// composeBlockedVector
//
// Build a blocked la::Vector (block_size = NFields) from NFields scalar
// la::Vectors (each with block_size = 1 and n_scalar_dofs entries).
//
// @param scalars      NFields scalar vectors; scalars[f] provides component f.
// @param dof_handler  Scalar DofHandler.
// ---------------------------------------------------------------------------
template <std::size_t NFields, typename DofHandlerType>
inline vulpes::la::Vector composeBlockedVector(
    const std::vector<vulpes::la::Vector>& scalars,
    const DofHandlerType& dof_handler) {
  assert(scalars.size() == NFields && "scalars.size() must equal NFields");

  vulpes::la::Vector blocked(dof_handler, static_cast<PetscInt>(NFields));

  const auto scalar_range = scalars[0].getOwnershipRange();
  const PetscInt n_local_scalar = scalar_range[1] - scalar_range[0];

  // For a blocked vector (block_size = NFields) the ownership range is given
  // in terms of individual entries: [first_block * NFields, last_block * NFields).
  // We convert to block indices for insertValuesBlocked.
  const auto blocked_range = blocked.getOwnershipRange();
  const PetscInt first_block =
      blocked_range[0] / static_cast<PetscInt>(NFields);

  std::vector<PetscScalar> values(NFields, 0.0);
  for (PetscInt i = 0; i < n_local_scalar; ++i) {
    for (std::size_t f = 0; f < NFields; ++f) {
      values[f] = scalars[f].toEigenMap()[i];
    }
    const PetscInt block_idx = first_block + i;
    blocked.insertValuesBlocked(values.data(), &block_idx, 1, INSERT_VALUES);
  }
  blocked.compress();
  return blocked;
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_DOF_COMPOSE_DECOMPOSE_HPP_
