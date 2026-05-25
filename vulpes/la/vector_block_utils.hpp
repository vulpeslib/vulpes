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


#ifndef VULPES_LA_VECTOR_BLOCK_UTILS_HPP_
#define VULPES_LA_VECTOR_BLOCK_UTILS_HPP_

#include <petscsys.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace la {

/**
 * @brief Extract one scalar component from a blocked vector.
 * @tparam DofHandlerType Type of the DOF handler used to build output vector
 * @param blocked_vec Input blocked vector
 * @param dof_handler DOF handler for the extracted scalar vector
 * @param f Component index to extract
 * @return Scalar vector containing component @p f of the blocked input
 */
template <typename DofHandlerType>
inline Vector extractComponent(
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

/**
 * @brief Extract all scalar components from a blocked vector.
 * @tparam NFields Number of components in the blocked vector
 * @tparam DofHandlerType Type of the DOF handler used to build output vectors
 * @param blocked_vec Input blocked vector
 * @param dof_handler DOF handler for extracted scalar vectors
 * @return Vector of scalar vectors, one per component
 */
template <std::size_t NFields, typename DofHandlerType>
inline std::vector<Vector> extractAllComponents(
    const Vector& blocked_vec, const DofHandlerType& dof_handler) {
  assert(
      blocked_vec.getBlockSize() == static_cast<PetscInt>(NFields) &&
      "blocked_vec block size must equal NFields");

  std::vector<Vector> components;
  components.reserve(NFields);
  for (std::size_t f = 0; f < NFields; ++f) {
    components.push_back(extractComponent(blocked_vec, dof_handler, f));
  }
  return components;
}

/**
 * @brief Merge scalar vectors into a blocked vector.
 * @tparam NFields Number of components in the output blocked vector
 * @tparam DofHandlerType Type of the DOF handler used to build output vector
 * @param scalars Scalar vectors to merge, one per component
 * @param dof_handler DOF handler for the merged blocked vector
 * @return Blocked vector with block size @p NFields
 */
template <std::size_t NFields, typename DofHandlerType>
inline Vector mergeBlockedVector(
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

/**
 * @brief Extract one scalar diagonal component from a blocked matrix.
 * @param blocked_mat Input blocked matrix
 * @param component Component index to extract from diagonal blocks
 * @param scalar_mat Output scalar matrix receiving extracted entries
 * @param zero_tol Values with absolute value <= zero_tol are skipped
 */
inline void extractDiagonalBlockComponent(
    const SparseMatrix& blocked_mat,
    std::size_t component,
    SparseMatrix& scalar_mat,
    double zero_tol = 0.0) {
  const PetscInt bs = blocked_mat.getBlockSize();
  assert(bs > 0);
  assert(static_cast<PetscInt>(component) < bs);

  const auto size = blocked_mat.getSize();
  assert(size[0] == size[1]);
  assert(size[0] % bs == 0);

  const auto scalar_size = scalar_mat.getSize();
  const PetscInt n_scalar = size[0] / bs;
  assert(scalar_size[0] == n_scalar && scalar_size[1] == n_scalar);

  const Eigen::MatrixXd dense = blocked_mat.toEigenDense();
  for (PetscInt i = 0; i < n_scalar; ++i) {
    for (PetscInt j = 0; j < n_scalar; ++j) {
      const double v =
          dense(i * bs + static_cast<PetscInt>(component),
                j * bs + static_cast<PetscInt>(component));
      if (std::abs(v) <= zero_tol) {
        continue;
      }
      scalar_mat.insertValue(v, i, j, INSERT_VALUES);
    }
  }
  scalar_mat.compress();
}

/**
 * @brief Merge scalar diagonal component matrices into a blocked matrix.
 * @tparam NFields Number of fields/components in blocked matrix
 * @param scalar_components Scalar component matrices to merge on block diagonal
 * @param blocked_mat Output blocked matrix
 * @param zero_tol Values with absolute value <= zero_tol are skipped
 */
template <std::size_t NFields>
inline void mergeDiagonalBlockedMatrix(
    const std::array<std::reference_wrapper<const SparseMatrix>, NFields>&
        scalar_components,
    SparseMatrix& blocked_mat,
    double zero_tol = 0.0) {
  const PetscInt bs = blocked_mat.getBlockSize();
  assert(bs == static_cast<PetscInt>(NFields));

  const auto blocked_size = blocked_mat.getSize();
  assert(blocked_size[0] == blocked_size[1]);
  assert(blocked_size[0] % bs == 0);
  const PetscInt n_scalar = blocked_size[0] / bs;

  for (std::size_t f = 0; f < NFields; ++f) {
    const Eigen::MatrixXd dense = scalar_components[f].get().toEigenDense();
    assert(dense.rows() == n_scalar && dense.cols() == n_scalar);
    for (PetscInt i = 0; i < n_scalar; ++i) {
      for (PetscInt j = 0; j < n_scalar; ++j) {
        const double v = dense(i, j);
        if (std::abs(v) <= zero_tol) {
          continue;
        }
        blocked_mat.insertValue(
            v,
            i * bs + static_cast<PetscInt>(f),
            j * bs + static_cast<PetscInt>(f),
            INSERT_VALUES);
      }
    }
  }
  blocked_mat.compress();
}

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_VECTOR_BLOCK_UTILS_HPP_
