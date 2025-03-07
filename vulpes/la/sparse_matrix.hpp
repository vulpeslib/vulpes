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

#ifndef VULPES_LA_SPARSE_MATRIX_HPP_
#define VULPES_LA_SPARSE_MATRIX_HPP_

#include <petscmat.h>
#include <petscsys.h>

#include <cstddef>
#include <memory>
#include <vector>

#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace la {

class SparseMatrix {
  static_assert(std::is_same_v<double, PetscScalar>);

 public:
  enum Type { Plain, IntelMKL, AcceleratedSIMD, Vectorized };

  template <typename DofHandler>
  SparseMatrix(const DofHandler& dof_handler, Type type = Plain) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    init(dof_handler, type);
  }

  template <typename DofHandler>
  PetscInt init(const DofHandler& dof_handler, Type type = Plain) {
    PetscCall(MatCreate(PETSC_COMM_WORLD, &m_petsc_matrix));

    switch (type) {
      case Plain:
        PetscCall(MatSetType(m_petsc_matrix, MATAIJ));
        break;
      case IntelMKL:
        PetscCall(MatSetType(m_petsc_matrix, MATAIJMKL));
        break;
      case AcceleratedSIMD:
        PetscCall(MatSetType(m_petsc_matrix, MATAIJSELL));
        break;
      case Vectorized:
        PetscCall(MatSetType(m_petsc_matrix, MATAIJPERM));
        break;
      default:
        assert(false && "Unhandled enum value");
        PetscCall(MatSetType(m_petsc_matrix, MATAIJ));
        break;
    }

    const PetscInt n_glob = dof_handler.ndofsGlobal();
    PetscInt dof_begin = 0;
    PetscInt dof_end = n_glob;
    if constexpr (DofHandler::parallel) {
      dof_begin = dof_handler.dofOffset()[mpi::rank()];
      dof_end = dof_handler.dofOffset()[mpi::rank() + 1];
    }
    const PetscInt n_loc = dof_end - dof_begin;
    // TODO: check not too imbalanced
    std::cout << "nloc" << n_loc << " rank" << mpi::rank() << std::endl;
    PetscCall(MatSetSizes(m_petsc_matrix, n_loc, n_loc, n_glob, n_glob));

    // TODO: benchmark this cost
    std::vector<PetscInt> dnn(n_loc, 0), onn(n_loc, 0);
    for (auto dof_id = dof_begin; dof_id < dof_end; ++dof_id) {
      // assert that the key is in the map
      const auto loc_dof_id =
          dof_handler.hasRenumbering()
              ? dof_handler.getCurrToRefNumbering().at(dof_id)
              : dof_id;
      const auto sp_row = dof_handler.getSparsityPattern()[loc_dof_id];
      for (const auto glob_dof_nz : sp_row) {
        if (dof_begin <= glob_dof_nz && glob_dof_nz < dof_end) {
          dnn[dof_id - dof_begin]++;
        } else {
          onn[dof_id - dof_begin]++;
        }
      }
    }

    // TODO: check the preallocation is correct
    if (type == AcceleratedSIMD) {
      PetscCall(MatMPISELLSetPreallocation(
          m_petsc_matrix, -1, dnn.data(), -1, onn.data()));
    } else {
      PetscCall(MatMPIAIJSetPreallocation(
          m_petsc_matrix, -1, dnn.data(), -1, onn.data()));
    }

    PetscCall(MatSetUp(m_petsc_matrix));
    return 0;
  }

  PetscInt compress() {
    PetscCall(MatAssemblyBegin(m_petsc_matrix, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(m_petsc_matrix, MAT_FINAL_ASSEMBLY));
    return 0;
  }
  PetscInt setValues(const Eigen::MatrixXd& loc_mat, const PetscInt* idxs) {
    assert(loc_mat.cols() == loc_mat.rows());
    const PetscInt n_loc = loc_mat.rows();
    return insertValues(loc_mat.data(), idxs, n_loc, INSERT_VALUES, false);
  }
  PetscInt addValues(const Eigen::MatrixXd& loc_mat, const PetscInt* idxs) {
    assert(loc_mat.cols() == loc_mat.rows());
    const PetscInt n_loc = loc_mat.rows();
    return insertValues(loc_mat.data(), idxs, n_loc, ADD_VALUES, false);
  }
  PetscInt setValues(
      const Eigen::Map<const Eigen::MatrixXd>& loc_mat, const PetscInt* idxs) {
    assert(loc_mat.cols() == loc_mat.rows());
    const PetscInt n_loc = loc_mat.rows();
    return insertValues(loc_mat.data(), idxs, n_loc, INSERT_VALUES, false);
  }
  PetscInt addValues(
      const Eigen::Map<const Eigen::MatrixXd>& loc_mat, const PetscInt* idxs) {
    assert(loc_mat.cols() == loc_mat.rows());
    const PetscInt n_loc = loc_mat.rows();
    return insertValues(loc_mat.data(), idxs, n_loc, ADD_VALUES, false);
  }

  PetscInt print() {
    PetscCall(PetscViewerPushFormat(
        PETSC_VIEWER_STDOUT_WORLD, PETSC_VIEWER_ASCII_MATLAB));
    PetscCall(MatView(m_petsc_matrix, PETSC_VIEWER_STDOUT_WORLD));
    return 0;
  }

  ~SparseMatrix() {
    [this]() {
      PetscCall(MatDestroy(&m_petsc_matrix));
      return 0;
    }();
  }

 protected:
  PetscInt insertValues(
      const PetscScalar* loc_mat,
      const PetscInt* idxs,
      PetscInt n_loc,
      InsertMode mode,
      bool row_oriented) {
    PetscCall(MatSetOption(
        m_petsc_matrix, MAT_ROW_ORIENTED,
        row_oriented ? PETSC_TRUE : PETSC_FALSE));
    PetscCall(
        MatSetValues(m_petsc_matrix, n_loc, idxs, n_loc, idxs, loc_mat, mode));
    return 0;
  }

  Mat m_petsc_matrix;
};
}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_SPARSE_MATRIX_HPP_
