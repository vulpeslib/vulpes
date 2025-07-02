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

#include <string>
#include <vector>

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
    case Block:
      PetscCallAbortWorld(MatSetType(m_petsc_matrix, MATBAIJ));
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

void SparseMatrix::allocateMatrix(
    Type type,
    const std::vector<PetscInt>& dnn,
    const std::vector<PetscInt>& onn,
    PetscInt block_size) {
  // TODO: check the preallocation is correct
  if (type == AcceleratedSIMD) {
    PetscCallAbortWorld(MatMPISELLSetPreallocation(
        m_petsc_matrix, -1, dnn.data(), -1, onn.data()));
  } else if (type == Block) {
    if (mpi::size() == 1) {
      std::vector<PetscInt> nnz = dnn;
      for (std::size_t i = 0; i < nnz.size(); ++i) {
        nnz[i] += onn[i];
      }
      PetscCallAbortWorld(MatSeqBAIJSetPreallocation(
          m_petsc_matrix, block_size, -1, nnz.data()));
    } else {
      PetscCallAbortWorld(MatMPIBAIJSetPreallocation(
          m_petsc_matrix, block_size, -1, dnn.data(), -1, onn.data()));
    }
  } else {
    if (mpi::size() == 1) {
      std::vector<PetscInt> nnz = dnn;
      for (std::size_t i = 0; i < nnz.size(); ++i) {
        nnz[i] += onn[i];
      }
      PetscCallAbortWorld(
          MatSeqAIJSetPreallocation(m_petsc_matrix, -1, nnz.data()));
    } else {
      PetscCallAbortWorld(MatMPIAIJSetPreallocation(
          m_petsc_matrix, -1, dnn.data(), -1, onn.data()));
    }
  }

  PetscCallAbortWorld(MatSetUp(m_petsc_matrix));
}

void SparseMatrix::compress() {
  PetscCallAbortWorld(MatAssemblyBegin(m_petsc_matrix, MAT_FINAL_ASSEMBLY));
  PetscCallAbortWorld(MatAssemblyEnd(m_petsc_matrix, MAT_FINAL_ASSEMBLY));
}

void SparseMatrix::print() const {
  PetscCallAbortWorld(PetscViewerPushFormat(
      PETSC_VIEWER_STDOUT_WORLD, PETSC_VIEWER_ASCII_MATLAB));
  PetscCallAbortWorld(MatView(m_petsc_matrix, PETSC_VIEWER_STDOUT_WORLD));
}

void SparseMatrix::saveAsMatlab(
    const std::string& filename, const std::string& matname) const {
  PetscViewer viewer;

  // Create a PETSc viewer for the specified file
  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERASCII));
  PetscCallAbortWorld(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
  PetscCallAbortWorld(PetscViewerFileSetName(viewer, filename.c_str()));

  // Set the format to MATLAB
  PetscCallAbortWorld(PetscViewerPushFormat(viewer, PETSC_VIEWER_ASCII_MATLAB));

  if (!matname.empty()) {
    // Set the variable name for the matrix in MATLAB
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_petsc_matrix, matname.c_str()));
  }

  // Write the matrix to the file
  PetscCallAbortWorld(MatView(m_petsc_matrix, viewer));

  // Clean up
  PetscCallAbortWorld(PetscViewerPopFormat(viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));
}

PetscReal SparseMatrix::norm(NormType normType) const {
  PetscReal norm = 0.0;
  PetscCallAbortWorld(MatNorm(m_petsc_matrix, normType, &norm));
  return norm;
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

void SparseMatrix::insertValuesBlocked(
    const PetscScalar* loc_mat,
    const PetscInt* idxs_row,
    const PetscInt* idxs_col,
    PetscInt n_loc,
    bool row_oriented,
    InsertMode mode) {
  PetscCallAbortWorld(MatSetOption(
      m_petsc_matrix, MAT_ROW_ORIENTED,
      row_oriented ? PETSC_TRUE : PETSC_FALSE));
  PetscCallAbortWorld(MatSetValuesBlocked(
      m_petsc_matrix, n_loc, idxs_row, n_loc, idxs_col, loc_mat, mode));
}

Eigen::MatrixXd SparseMatrix::toEigenDense() const {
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

std::pair<PetscInt, PetscInt> SparseMatrix::getMatrixSizes() const {
  PetscInt global_size, local_size;
  PetscCallAbortWorld(MatGetSize(m_petsc_matrix, &global_size, nullptr));
  PetscCallAbortWorld(MatGetLocalSize(m_petsc_matrix, &local_size, nullptr));
  return {local_size, global_size};
}

void SparseMatrix::vmult(const Vector& in, Vector& out) const {
  PetscCallAbortWorld(
      MatMult(m_petsc_matrix, in.getPetscVector(), out.getPetscVector()));
}
void SparseMatrix::vmultT(const Vector& in, Vector& out) const {
  PetscCallAbortWorld(MatMultTranspose(
      m_petsc_matrix, in.getPetscVector(), out.getPetscVector()));
}
void SparseMatrix::vmultAdd(
    const Vector& in_mult, const Vector& in_add, Vector& out) const {
  PetscCallAbortWorld(MatMultAdd(
      m_petsc_matrix, in_mult.getPetscVector(), in_add.getPetscVector(),
      out.getPetscVector()));
}
void SparseMatrix::vmultTAdd(
    const Vector& in_mult, const Vector& in_add, Vector& out) const {
  PetscCallAbortWorld(MatMultTransposeAdd(
      m_petsc_matrix, in_mult.getPetscVector(), in_add.getPetscVector(),
      out.getPetscVector()));
}

SparseMatrix SparseMatrix::matMult(
    const SparseMatrix& B, PetscReal fill) const {
  Mat C;
  PetscCallAbortWorld(MatMatMult(
      m_petsc_matrix, B.getPetscMatrix(), MAT_INITIAL_MATRIX, fill, &C));
  return SparseMatrix(C);
}

void SparseMatrix::matMult_(
    const SparseMatrix& B, SparseMatrix& C, PetscReal fill) const {
  PetscCallAbortWorld(MatMatMult(
      m_petsc_matrix, B.getPetscMatrix(), MAT_REUSE_MATRIX, fill,
      &C.getPetscMatrix()));
}

SparseMatrix SparseMatrix::matMultTranspose(
    const SparseMatrix& B, PetscReal fill) const {
  Mat C;
  PetscCallAbortWorld(MatMatTransposeMult(
      m_petsc_matrix, B.getPetscMatrix(), MAT_INITIAL_MATRIX, fill, &C));
  return SparseMatrix(C);
}

void SparseMatrix::matMultTranspose_(
    const SparseMatrix& B, SparseMatrix& C, PetscReal fill) const {
  PetscCallAbortWorld(MatMatTransposeMult(
      m_petsc_matrix, B.getPetscMatrix(), MAT_REUSE_MATRIX, fill,
      &C.getPetscMatrix()));
}

SparseMatrix SparseMatrix::transposeMatMult(
    const SparseMatrix& B, PetscReal fill) const {
  Mat C;
  PetscCallAbortWorld(MatTransposeMatMult(
      m_petsc_matrix, B.getPetscMatrix(), MAT_INITIAL_MATRIX, fill, &C));
  return SparseMatrix(C);
}

void SparseMatrix::transposeMatMult_(
    const SparseMatrix& B, SparseMatrix& C, PetscReal fill) const {
  PetscCallAbortWorld(MatTransposeMatMult(
      m_petsc_matrix, B.getPetscMatrix(), MAT_REUSE_MATRIX, fill,
      &C.getPetscMatrix()));
}

void SparseMatrix::addScaledMatrix(
    const SparseMatrix& other, PetscScalar scale, MatStructure str) {
  // Use MatAXPY to add a scaled matrix to the current matrix
  PetscCallAbortWorld(
      MatAXPY(m_petsc_matrix, scale, other.getPetscMatrix(), str));
}

SparseMatrix::~SparseMatrix() {
  PetscCallAbortWorld(MatDestroy(&m_petsc_matrix));
}

}  // namespace la
}  // namespace vulpes
