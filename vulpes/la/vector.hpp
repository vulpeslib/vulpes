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

#ifndef VULPES_LA_VECTOR_HPP_
#define VULPES_LA_VECTOR_HPP_

#include <petscsys.h>
#include <petscvec.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/la/petsc_utils.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace la {

class Vector {
  static_assert(std::is_same_v<double, PetscScalar>);

 public:
  template <typename DofHandler>
  explicit Vector(const DofHandler& dof_handler, PetscInt block_size = 1) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    init(dof_handler, block_size);
  }

  explicit Vector(const std::pair<PetscInt, PetscInt>& sizes) {
    createVector();                             // Create the PETSc vector
    setVectorSizes(sizes.first, sizes.second);  // Set local and global sizes
    setupVector();                              // Finalize setup
  }

  // Deep copy assignment operator
  Vector& operator=(const Vector& other);

  // Deep copy copy constructor
  Vector(const Vector& other);

  template <typename DofHandler>
  void init(const DofHandler& dof_handler, PetscInt block_size) {
    createVector();
    if (block_size > 1) {
      PetscCallAbortWorld(VecSetBlockSize(m_petsc_vector, block_size));
    }
    const PetscInt n_glob = dof_handler.ndofsGlobal();
    PetscInt dof_begin = 0;
    PetscInt dof_end = n_glob;
    if constexpr (DofHandler::parallel) {
      dof_begin = dof_handler.dofOffset()[mpi::rank()];
      dof_end = dof_handler.dofOffset()[mpi::rank() + 1];
    }
    const PetscInt n_loc = dof_end - dof_begin;
    setVectorSizes(n_loc * block_size, n_glob * block_size);
    setupVector();
  }

  void copy(const Vector& other);

  void compress();
  void print() const;
  void save(
      const std::string& filename,
      const std::string& vecname = "",
      PetscViewerFormat format = PETSC_VIEWER_ASCII_MATLAB) const;

  void insertValues(
      const PetscScalar* values,
      const PetscInt* indices,
      PetscInt n_values,
      InsertMode mode = ADD_VALUES);

  void insertValuesBlocked(
      const PetscScalar* values,
      const PetscInt* indices,
      PetscInt n_values,
      InsertMode mode = ADD_VALUES);

  void insertValues(
      const Eigen::Map<const Eigen::MatrixXd>& loc_vec,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs,
      InsertMode mode = ADD_VALUES);

  void insertValuesBlocked(
      const Eigen::Map<const Eigen::MatrixXd>& loc_vec,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs,
      InsertMode mode = ADD_VALUES);

  void setValue(
      PetscInt idx, PetscScalar value, InsertMode mode = INSERT_VALUES);
  PetscScalar getValue(PetscInt idx) const;

  void getLocalValues(std::vector<PetscScalar>& values) const;
  std::array<PetscInt, 2> getOwnershipRange() const;
  PetscInt getBlockSize() const;

  Eigen::Map<const Eigen::VectorXd> toEigenMap() const;

  std::pair<PetscInt, PetscInt> getLocAndGlobSize() const;
  const Vec& getPetscVector() const { return m_petsc_vector; }
  Vec& getPetscVector() { return m_petsc_vector; }

  void zero();
  void set(double value);
  void scale(double value);
  PetscScalar norm(NormType norm_type = NORM_2) const;
  // this += x
  void add(const Vector& x) { addScaled(1.0, x); }
  // this += alpha x
  void add(PetscScalar alpha, const Vector& x);
  // this = x + alpha this
  void addScaled(PetscScalar alpha, const Vector& x);
  // this = alpha x + beta this
  void addGeneric(PetscScalar alpha, PetscScalar beta, const Vector& x);
  // this = alpha x + y
  void addCouple(PetscScalar alpha, const Vector& x, const Vector& y);
  // this = alpha x + beta y + gamma this
  void addTriplet(
      PetscScalar alpha,
      PetscScalar beta,
      PetscScalar gamma,
      const Vector& x,
      const Vector& y);
  // Replaces each component of a vector by its p-th power
  void pow(PetscScalar power);
  PetscInt getSize() const;
  PetscInt getLocalSize() const;
  PetscScalar sum() const;

  ~Vector();

 protected:
  void createVector();
  void setVectorSizes(const PetscInt n_loc, const PetscInt n_glob);
  void setupVector();

  Vec m_petsc_vector;
};

double dot(const Vector& a, const Vector& b);

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_VECTOR_HPP_
