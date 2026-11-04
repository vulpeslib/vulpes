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
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace la {

/**
 * @brief Extract one scalar component from a blocked vector into an existing
 * scalar vector (owned entries; ghost entries untouched).
 *
 * Deduces the block size from the size ratio blocked/scalar and calls
 * VecSetBlockSize before gathering, so this works even when blocked_vec
 * was constructed without an explicit block size (e.g. from a size-only
 * constructor such as an RK stage scratch vector). Symmetric counterpart
 * to addComponent (which uses VecStrideScatter).
 *
 * @param blocked_vec Input blocked vector
 * @param f Component index to extract
 * @param comp Scalar vector receiving component @p f
 */
inline void extractComponent(
    const Vector& blocked_vec, std::size_t f, Vector& comp) {
  const PetscInt scalar_glob = comp.getLocAndGlobSize().second;
  const PetscInt blocked_glob = blocked_vec.getLocAndGlobSize().second;
  assert(
      blocked_glob % scalar_glob == 0 &&
      "blocked size not a multiple of scalar size");
  const PetscInt nfields = blocked_glob / scalar_glob;
  assert(static_cast<PetscInt>(f) < nfields && "Component index out of range");
  // Setting the block size corrects under-specified metadata on the input;
  // it is idempotent when the block size is already nfields.
  Vec petsc_vec = blocked_vec.getPetscVector();
  PetscCallAbortWorld(VecSetBlockSize(petsc_vec, nfields));
  PetscCallAbortWorld(VecStrideGather(
      blocked_vec.getPetscVector(), static_cast<PetscInt>(f),
      comp.getPetscVector(), INSERT_VALUES));
}

/**
 * @brief Extract one scalar component from a blocked vector into a new vector.
 *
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
  Vector comp(dof_handler);
  extractComponent(blocked_vec, f, comp);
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
  // Re-apply block size after VecSetFromOptions, which may not preserve it
  // for VECMPI (mirrors the pattern in addComponent / extractComponent).
  PetscCallAbortWorld(VecSetBlockSize(
      blocked.getPetscVector(), static_cast<PetscInt>(NFields)));

  for (std::size_t f = 0; f < NFields; ++f) {
    assert(
        scalars[f].getBlockSize() == 1 &&
        "scalar components must be plain vectors");
    PetscCallAbortWorld(VecStrideScatter(
        scalars[f].getPetscVector(), static_cast<PetscInt>(f),
        blocked.getPetscVector(), INSERT_VALUES));
  }
  return blocked;
}

/**
 * @brief Add a scalar vector into one stride of a blocked vector.
 *
 * Deduces the block size from the size ratio blocked/scalar and calls
 * VecSetBlockSize before scattering, so this works even when blocked_vec
 * was constructed without an explicit block size (e.g. from a size-only
 * constructor).
 *
 * @param scalar_vec Scalar source vector (block size 1)
 * @param blocked_vec Blocked destination vector (accumulates with ADD_VALUES)
 * @param f Component (stride) index to scatter into
 */
inline void addComponent(
    const Vector& scalar_vec, Vector& blocked_vec, std::size_t f) {
  const PetscInt scalar_glob = scalar_vec.getLocAndGlobSize().second;
  const PetscInt blocked_glob = blocked_vec.getLocAndGlobSize().second;
  assert(
      blocked_glob % scalar_glob == 0 &&
      "blocked size not a multiple of scalar size");
  const PetscInt nfields = blocked_glob / scalar_glob;
  assert(static_cast<PetscInt>(f) < nfields && "Component index out of range");
  PetscCallAbortWorld(VecSetBlockSize(blocked_vec.getPetscVector(), nfields));
  PetscCallAbortWorld(VecStrideScatter(
      scalar_vec.getPetscVector(), static_cast<PetscInt>(f),
      blocked_vec.getPetscVector(), ADD_VALUES));
}

/**
 * @brief Largest scalar dimension for which the dense helpers below call
 * toEigenDense(). Beyond it the O(N^2) dense allocation would exhaust memory,
 * so these helpers abort.
 */
static constexpr PetscInt kMaxDenseExtractSize = 2000;

/**
 * @brief Extract one scalar diagonal component from a blocked matrix.
 * @param blocked_mat Input blocked matrix
 * @param component Component index to extract from diagonal blocks
 * @param scalar_mat Output scalar matrix receiving extracted entries
 * @param zero_tol Values with absolute value <= zero_tol are skipped
 * @note Goes through a dense copy and aborts above kMaxDenseExtractSize scalar
 * rows. For larger matrices, project with the blocked matrix itself
 * (assemble::dg::l2ProjectExpressionBlockedSubset) or assemble the scalar
 * matrix directly from a scalar weak form.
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

  const PetscInt n_scalar = size[0] / bs;
  assert(
      scalar_mat.getSize()[0] == n_scalar &&
      scalar_mat.getSize()[1] == n_scalar);

  PetscCheckAbort(
      n_scalar <= kMaxDenseExtractSize, PETSC_COMM_WORLD, PETSC_ERR_SUP,
      "extractDiagonalBlockComponent: %" PRId64
      " scalar rows exceed the dense extraction limit %" PRId64
      ". Project with the blocked matrix itself "
      "(assemble::dg::l2ProjectExpressionBlockedSubset) or assemble the "
      "scalar matrix directly from a scalar weak form.",
      static_cast<int64_t>(n_scalar),
      static_cast<int64_t>(kMaxDenseExtractSize));

  const Eigen::MatrixXd dense = blocked_mat.toEigenDense();
  for (PetscInt i = 0; i < n_scalar; ++i) {
    for (PetscInt j = 0; j < n_scalar; ++j) {
      const double v = dense(
          i * bs + static_cast<PetscInt>(component),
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
 * @note Goes through dense copies and aborts above kMaxDenseExtractSize scalar
 * rows. For larger matrices, assemble the blocked matrix directly from an
 * NFields-component weak form.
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

  PetscCheckAbort(
      n_scalar <= kMaxDenseExtractSize, PETSC_COMM_WORLD, PETSC_ERR_SUP,
      "mergeDiagonalBlockedMatrix: %" PRId64
      " scalar rows exceed the dense merge limit %" PRId64
      ". Assemble the blocked matrix directly from an NFields-component "
      "weak form.",
      static_cast<int64_t>(n_scalar),
      static_cast<int64_t>(kMaxDenseExtractSize));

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
            v, i * bs + static_cast<PetscInt>(f),
            j * bs + static_cast<PetscInt>(f), INSERT_VALUES);
      }
    }
  }
  blocked_mat.compress();
}

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_VECTOR_BLOCK_UTILS_HPP_
