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

// Author: [Your Name]

#ifndef VULPES_LA_VECTOR_HPP_
#define VULPES_LA_VECTOR_HPP_

#include <petscsys.h>
#include <petscvec.h>

#include <cstddef>
#include <memory>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace la {

class Vector {
  static_assert(std::is_same_v<double, PetscScalar>);

 public:
  template <typename DofHandler>
  Vector(const DofHandler& dof_handler) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    init(dof_handler);
  }

  template <typename DofHandler>
  void init(const DofHandler& dof_handler) {
    createVector();
    const PetscInt n_glob = dof_handler.ndofsGlobal();
    PetscInt dof_begin = 0;
    PetscInt dof_end = n_glob;
    if constexpr (DofHandler::parallel) {
      dof_begin = dof_handler.dofOffset()[mpi::rank()];
      dof_end = dof_handler.dofOffset()[mpi::rank() + 1];
    }
    const PetscInt n_loc = dof_end - dof_begin;
    setVectorSizes(n_loc, n_glob);
    setupVector();
  }

  void compress();
  void print();

  void insertValues(
      const PetscScalar* values,
      const PetscInt* indices,
      PetscInt n_values,
      InsertMode mode = ADD_VALUES);

  void setValue(
      PetscInt idx, PetscScalar value, InsertMode mode = INSERT_VALUES);
  PetscScalar getValue(PetscInt idx) const;

  void getLocalValues(std::vector<PetscScalar>& values) const;

  Eigen::VectorXd toEigen();
  const Vec& getPetscVector() const { return m_petsc_vector; }
  Vec& getPetscVector() { return m_petsc_vector; }

  void zero();
  PetscScalar norm2() const;

  ~Vector();

 protected:
  void createVector();
  void setVectorSizes(const PetscInt n_loc, const PetscInt n_glob);
  void setupVector();

  Vec m_petsc_vector;
};

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_VECTOR_HPP_
