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

#include "vulpes/la/sparse_matrix.hpp"

namespace vulpes {
namespace la {

void SparseMatrix::createMatrix(Type type) {
  PetscCallAbortWorld(MatCreate(PETSC_COMM_WORLD, &m_petsc_matrix));

  switch (type) {
    case Plain:
      PetscCallAbortWorld(MatSetType(m_petsc_matrix, MATAIJ));
      break;
    case IntelMKL:
      PetscCallAbortWorld(MatSetType(m_petsc_matrix, MATAIJMKL));
      break;
    case AcceleratedSIMD:
      PetscCallAbortWorld(MatSetType(m_petsc_matrix, MATAIJSELL));
      break;
    case Vectorized:
      PetscCallAbortWorld(MatSetType(m_petsc_matrix, MATAIJPERM));
      break;
    default:
      assert(false && "Unhandled enum value");
      PetscCallAbortWorld(MatSetType(m_petsc_matrix, MATAIJ));
      break;
  }
}

void SparseMatrix::setMatrixSizes(const PetscInt n_loc, const PetscInt n_glob) {
  PetscCallAbortWorld(
      MatSetSizes(m_petsc_matrix, n_loc, n_loc, n_glob, n_glob));
}

void SparseMatrix::allocateMatrix(Type type, 
                                 const std::vector<PetscInt>& dnn, 
                                 const std::vector<PetscInt>& onn) {
  // TODO: check the preallocation is correct
  if (type == AcceleratedSIMD) {
    PetscCallAbortWorld(MatMPISELLSetPreallocation(
        m_petsc_matrix, -1, dnn.data(), -1, onn.data()));
  } else {
    PetscCallAbortWorld(MatMPIAIJSetPreallocation(
        m_petsc_matrix, -1, dnn.data(), -1, onn.data()));
  }

  PetscCallAbortWorld(MatSetUp(m_petsc_matrix));
}

void SparseMatrix::compress() {
  PetscCallAbortWorld(MatAssemblyBegin(m_petsc_matrix, MAT_FINAL_ASSEMBLY));
  PetscCallAbortWorld(MatAssemblyEnd(m_petsc_matrix, MAT_FINAL_ASSEMBLY));
}

void SparseMatrix::print() {
  PetscCallAbortWorld(PetscViewerPushFormat(
      PETSC_VIEWER_STDOUT_WORLD, PETSC_VIEWER_ASCII_MATLAB));
  PetscCallAbortWorld(MatView(m_petsc_matrix, PETSC_VIEWER_STDOUT_WORLD));
}

void SparseMatrix::insertValues(
    const PetscScalar* loc_mat,
    const PetscInt* idxs_row,
    const PetscInt* idxs_col,
    PetscInt n_loc,
    bool row_oriented,
    InsertMode mode) {
  PetscCallAbortWorld(MatSetOption(
      m_petsc_matrix, MAT_ROW_ORIENTED,
      row_oriented ? PETSC_TRUE : PETSC_FALSE));
  PetscCallAbortWorld(MatSetValues(
      m_petsc_matrix, n_loc, idxs_row, n_loc, idxs_col, loc_mat, mode));
}

Eigen::MatrixXd SparseMatrix::toDense() {
  PetscInt rows, cols;
  PetscCallAbortWorld(MatGetSize(m_petsc_matrix, &rows, &cols));

  Eigen::MatrixXd eigen_mat(rows, cols);
  eigen_mat.setZero();

  PetscInt row_start, row_end, col_start, col_end;
  PetscCallAbortWorld(
      MatGetOwnershipRange(m_petsc_matrix, &row_start, &row_end));
  PetscCallAbortWorld(
      MatGetOwnershipRangeColumn(m_petsc_matrix, &col_start, &col_end));

  for (PetscInt row = row_start; row < row_end; row++) {
    PetscInt ncols;
    const PetscInt* cols_idx;
    const PetscScalar* vals;
    PetscCallAbortWorld(
        MatGetRow(m_petsc_matrix, row, &ncols, &cols_idx, &vals));
    for (PetscInt j = 0; j < ncols; j++) {
      eigen_mat(row, cols_idx[j]) = vals[j];
    }
    PetscCallAbortWorld(
        MatRestoreRow(m_petsc_matrix, row, &ncols, &cols_idx, &vals));
  }

  return eigen_mat;
}

SparseMatrix::~SparseMatrix() { 
  PetscCallAbortWorld(MatDestroy(&m_petsc_matrix)); 
}

}  // namespace la
}  // namespace vulpes