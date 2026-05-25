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

#ifndef VULPES_LA_VECTOR_BLOCK_UTILS_HPP_
#define VULPES_LA_VECTOR_BLOCK_UTILS_HPP_

#include <petscsys.h>

#include <cassert>
#include <cstddef>
#include <vector>

#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace la {

// Extract scalar component f from a blocked vector.
template <typename DofHandlerType>
inline Vector decomposeComponent(
    const Vector& blocked_vec,
    const DofHandlerType& dof_handler,
    std::size_t f) {
  const PetscInt bs = blocked_vec.getBlockSize();
  assert(static_cast<PetscInt>(f) < bs && "Component index out of range");

  const auto eigen_map = blocked_vec.toEigenMap();
  const PetscInt n_local_scalar = static_cast<PetscInt>(eigen_map.size()) / bs;

  Vector comp(dof_handler);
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

// Extract all NFields scalar components from a blocked vector.
template <std::size_t NFields, typename DofHandlerType>
inline std::vector<Vector> decomposeAllComponents(
    const Vector& blocked_vec, const DofHandlerType& dof_handler) {
  assert(
      blocked_vec.getBlockSize() == static_cast<PetscInt>(NFields) &&
      "blocked_vec block size must equal NFields");

  std::vector<Vector> components;
  components.reserve(NFields);
  for (std::size_t f = 0; f < NFields; ++f) {
    components.push_back(decomposeComponent(blocked_vec, dof_handler, f));
  }
  return components;
}

// Build a blocked vector (block_size = NFields) from NFields scalar vectors.
template <std::size_t NFields, typename DofHandlerType>
inline Vector composeBlockedVector(
    const std::vector<Vector>& scalars, const DofHandlerType& dof_handler) {
  assert(scalars.size() == NFields && "scalars.size() must equal NFields");

  Vector blocked(dof_handler, static_cast<PetscInt>(NFields));

  const auto scalar_range = scalars[0].getOwnershipRange();
  const PetscInt n_local_scalar = scalar_range[1] - scalar_range[0];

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

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_VECTOR_BLOCK_UTILS_HPP_
