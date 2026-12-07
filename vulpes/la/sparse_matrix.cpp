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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/la/sparse_matrix.hpp"

#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace vulpes {
namespace la {

SparseMatrix::SparseMatrix(
    const SparseMatrix& other, MatDuplicateOption duplicate_options) {
  PetscCallAbortWorld(
      MatDuplicate(other.m_petsc_matrix, duplicate_options, &m_petsc_matrix));
}

SparseMatrix::SparseMatrix(PetscInt loc_size, PetscInt glob_size, Type type) {
  createMatrix(type);
  setMatrixSizes(loc_size, glob_size);
  PetscCallAbortWorld(MatSetUp(m_petsc_matrix));
}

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
      PetscCheckAbort(
          false, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE,
          "Unhandled SparseMatrix type");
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
  PetscViewer viewer;
  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERASCII));
  PetscCallAbortWorld(PetscViewerPushFormat(viewer, PETSC_VIEWER_ASCII_COMMON));
  PetscCallAbortWorld(MatView(m_petsc_matrix, viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));
}

void SparseMatrix::save(
    const std::string& filename,
    const std::string& matname,
    PetscViewerFormat format) const {
  PetscViewer viewer;

  // Create a PETSc viewer for the specified file
  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERASCII));
  PetscCallAbortWorld(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
  PetscCallAbortWorld(PetscViewerFileSetName(viewer, filename.c_str()));

  PetscCallAbortWorld(PetscViewerPushFormat(viewer, format));

  if (!matname.empty()) {
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_petsc_matrix, matname.c_str()));
  }

  // Write the matrix to the file
  PetscCallAbortWorld(MatView(m_petsc_matrix, viewer));

  // Clean up
  PetscCallAbortWorld(PetscViewerPopFormat(viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));
}

void SparseMatrix::saveBinary(
    const std::string& filename, const std::string& matname) const {
  PetscViewer viewer;

  PetscCallAbortWorld(PetscViewerCreate(PETSC_COMM_WORLD, &viewer));
  PetscCallAbortWorld(PetscViewerSetType(viewer, PETSCVIEWERBINARY));
  PetscCallAbortWorld(PetscViewerFileSetMode(viewer, FILE_MODE_WRITE));
  PetscCallAbortWorld(PetscViewerFileSetName(viewer, filename.c_str()));

  if (!matname.empty()) {
    PetscCallAbortWorld(
        PetscObjectSetName((PetscObject)m_petsc_matrix, matname.c_str()));
  }

  PetscCallAbortWorld(MatView(m_petsc_matrix, viewer));
  PetscCallAbortWorld(PetscViewerDestroy(&viewer));
}

PetscReal SparseMatrix::norm(NormType normType) const {
  PetscReal norm = 0.0;
  PetscCallAbortWorld(MatNorm(m_petsc_matrix, normType, &norm));
  return norm;
}

std::array<PetscInt, 2> SparseMatrix::getSize() const {
  std::array<PetscInt, 2> size;
  PetscCallAbortWorld(MatGetSize(m_petsc_matrix, &size[0], &size[1]));
  return size;
}

PetscInt SparseMatrix::getBlockSize() const {
  PetscInt block_size;
  PetscCallAbortWorld(MatGetBlockSize(m_petsc_matrix, &block_size));
  return block_size;
}

void SparseMatrix::copy(const la::SparseMatrix& src, MatStructure str) {
  PetscCallAbortWorld(MatCopy(src.getPetscMatrix(), m_petsc_matrix, str));
}

void SparseMatrix::zero() {
  PetscCallAbortWorld(MatZeroEntries(m_petsc_matrix));
}

void SparseMatrix::insertValue(
    PetscScalar value, PetscInt i, PetscInt j, InsertMode mode) {
  PetscCallAbortWorld(MatSetValue(m_petsc_matrix, i, j, value, mode));
}

void SparseMatrix::insertValues(
    const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>&
        idxs_row_col,
    DataLayout orientation,
    InsertMode mode) {
  assert(loc_mat.innerStride() == 1);
  assert(loc_mat.outerStride() == loc_mat.rows());
  assert(loc_mat.rows() == idxs_row_col.size());
  assert(loc_mat.cols() == idxs_row_col.size());
  insertValues(
      loc_mat.data(), idxs_row_col.data(), idxs_row_col.data(),
      idxs_row_col.size(), orientation, mode);
}

void SparseMatrix::insertValues(
    const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_row,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_col,
    DataLayout orientation,
    InsertMode mode) {
  assert(loc_mat.innerStride() == 1);
  assert(loc_mat.outerStride() == loc_mat.rows());
  assert(loc_mat.rows() == idxs_row.size());
  assert(loc_mat.cols() == idxs_col.size());
  assert(idxs_row.size() == idxs_col.size());
  insertValues(
      loc_mat.data(), idxs_row.data(), idxs_col.data(), idxs_row.size(),
      orientation, mode);
}

void SparseMatrix::insertValuesBlocked(
    const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>&
        idxs_row_col,
    DataLayout orientation,
    InsertMode mode) {
  assert(loc_mat.innerStride() == 1);
  assert(loc_mat.outerStride() == loc_mat.rows());
  assert(loc_mat.rows() / getBlockSize() == idxs_row_col.size());
  assert(loc_mat.cols() / getBlockSize() == idxs_row_col.size());
  insertValuesBlocked(
      loc_mat.data(), idxs_row_col.data(), idxs_row_col.data(),
      idxs_row_col.size(), orientation, mode);
}

void SparseMatrix::insertValuesBlocked(
    const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_row,
    const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_col,
    DataLayout orientation,
    InsertMode mode) {
  assert(loc_mat.innerStride() == 1);
  assert(loc_mat.outerStride() == loc_mat.rows());
  assert(loc_mat.rows() / getBlockSize() == idxs_row.size());
  assert(loc_mat.cols() / getBlockSize() == idxs_col.size());
  assert(idxs_row.size() == idxs_col.size());
  insertValuesBlocked(
      loc_mat.data(), idxs_row.data(), idxs_col.data(), idxs_row.size(),
      orientation, mode);
}

void SparseMatrix::insertValues(
    const PetscScalar* loc_mat,
    const PetscInt* idxs_row,
    const PetscInt* idxs_col,
    PetscInt n_loc,
    DataLayout orientation,
    InsertMode mode) {
  PetscCallAbortWorld(MatSetOption(
      m_petsc_matrix, MAT_ROW_ORIENTED,
      (orientation == RowMajor) ? PETSC_TRUE : PETSC_FALSE));
  PetscCallAbortWorld(MatSetValues(
      m_petsc_matrix, n_loc, idxs_row, n_loc, idxs_col, loc_mat, mode));
}

// PETSc bug (src/mat/utils/matstash.c): a column-major MatSetValuesBlocked
// insertion of more than one block into rows owned by another rank of a
// preallocated MPIBAIJ matrix stores block (i,j) as block (j,i).
// Fixed upstream by https://gitlab.com/petsc/petsc/-/merge_requests/9816
// (3.26.x).
// Once a fixed PETSc version is released, wrap this conversion in
// #if PETSC_VERSION_LT(3, 26, <patch>) and use the original implementation
// commented out below otherwise. Older PETSc (e.g. Ubuntu's 3.22) still
// needs this workaround.
// test/parallel/test_mpi_assembly_blocked.cpp fails at 2 ranks without it.
void SparseMatrix::insertValuesBlocked(
    const PetscScalar* loc_mat,
    const PetscInt* idxs_row,
    const PetscInt* idxs_col,
    PetscInt n_loc,
    DataLayout orientation,
    InsertMode mode) {
  const PetscScalar* values = loc_mat;
  std::vector<PetscScalar> row_major;
  if (orientation == ColumnMajor) {
    const PetscInt N = n_loc * getBlockSize();
    row_major.resize(N * N);
    for (PetscInt i = 0; i < N; ++i) {
      for (PetscInt j = 0; j < N; ++j) {
        row_major[i * N + j] = loc_mat[j * N + i];
      }
    }
    values = row_major.data();
  }
  PetscCallAbortWorld(
      MatSetOption(m_petsc_matrix, MAT_ROW_ORIENTED, PETSC_TRUE));
  PetscCallAbortWorld(MatSetValuesBlocked(
      m_petsc_matrix, n_loc, idxs_row, n_loc, idxs_col, values, mode));
}

// ORIGINAL IMPLEMENTATION: restore when the minimum supported PETSc version
// includes the upstream fix.
// void SparseMatrix::insertValuesBlocked(
//     const PetscScalar* loc_mat,
//     const PetscInt* idxs_row,
//     const PetscInt* idxs_col,
//     PetscInt n_loc,
//     DataLayout orientation,
//     InsertMode mode) {
//   PetscCallAbortWorld(MatSetOption(
//       m_petsc_matrix, MAT_ROW_ORIENTED,
//       (orientation == RowMajor) ? PETSC_TRUE : PETSC_FALSE));
//   PetscCallAbortWorld(MatSetValuesBlocked(
//       m_petsc_matrix, n_loc, idxs_row, n_loc, idxs_col, loc_mat, mode));
// }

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

namespace {

// Runs a PETSc matrix product into C. A new product is built in a temporary
// matrix before the one held by C is destroyed, so C may be A or B
void matProduct(
    PetscErrorCode (*product)(Mat, Mat, MatReuse, PetscReal, Mat*),
    Mat A,
    Mat B,
    Mat& C,
    MatReuse reuse,
    PetscReal fill) {
  if (reuse != MAT_INITIAL_MATRIX) {
    PetscCallAbortWorld(product(A, B, reuse, fill, &C));
    return;
  }
  Mat result;
  PetscCallAbortWorld(product(A, B, reuse, fill, &result));
  PetscCallAbortWorld(MatDestroy(&C));
  C = result;
}

}  // namespace

void SparseMatrix::matMult(
    const SparseMatrix& B,
    SparseMatrix& C,
    MatReuse reuse,
    PetscReal fill) const {
  matProduct(
      MatMatMult, m_petsc_matrix, B.getPetscMatrix(), C.getPetscMatrix(), reuse,
      fill);
}

void SparseMatrix::matMultTranspose(
    const SparseMatrix& B,
    SparseMatrix& C,
    MatReuse reuse,
    PetscReal fill) const {
  matProduct(
      MatMatTransposeMult, m_petsc_matrix, B.getPetscMatrix(),
      C.getPetscMatrix(), reuse, fill);
}

void SparseMatrix::transposeMatMult(
    const SparseMatrix& B,
    SparseMatrix& C,
    MatReuse reuse,
    PetscReal fill) const {
  matProduct(
      MatTransposeMatMult, m_petsc_matrix, B.getPetscMatrix(),
      C.getPetscMatrix(), reuse, fill);
}

void SparseMatrix::addScaledMatrix(
    const SparseMatrix& other, PetscScalar scale, MatStructure str) {
  if (scale == 0.0) {
    return;
  }
  PetscCallAbortWorld(
      MatAXPY(m_petsc_matrix, scale, other.getPetscMatrix(), str));
}

void SparseMatrix::scale(PetscScalar value) {
  PetscCallAbortWorld(MatScale(m_petsc_matrix, value));
}

void SparseMatrix::setNearNullSpace(const Vector& v) {
  Vec basis;
  PetscCallAbortWorld(VecDuplicate(v.getPetscVector(), &basis));
  PetscCallAbortWorld(VecCopy(v.getPetscVector(), basis));
  PetscCallAbortWorld(VecNormalize(basis, nullptr));
  MatNullSpace null_space;
  PetscCallAbortWorld(MatNullSpaceCreate(
      PetscObjectComm(reinterpret_cast<PetscObject>(m_petsc_matrix)),
      PETSC_FALSE, 1, &basis, &null_space));
  PetscCallAbortWorld(MatSetNearNullSpace(m_petsc_matrix, null_space));
  PetscCallAbortWorld(MatNullSpaceDestroy(&null_space));
  PetscCallAbortWorld(VecDestroy(&basis));
}

void SparseMatrix::pinDof(PetscInt dof_idx, PetscScalar value) {
  // Use PETSc's MatZeroRowsColumns to zero both the row and column,
  // preserving symmetry. This sets the diagonal to the given value and
  // zeros all off-diagonal entries in the row and column.
  PetscCallAbortWorld(
      MatZeroRowsColumns(m_petsc_matrix, 1, &dof_idx, value, nullptr, nullptr));
}

bool SparseMatrix::compareSparseMatrices(
    const SparseMatrix& mat1, const SparseMatrix& mat2, double tolerance) {
  auto size1 = mat1.getSize();
  auto size2 = mat2.getSize();

  if (size1[0] != size2[0] || size1[1] != size2[1]) {
    std::cout << "Matrix sizes do not match: (" << size1[0] << "," << size1[1]
              << ") vs (" << size2[0] << "," << size2[1] << ")" << std::endl;
    return false;
  }

  // Create difference matrix: diff = mat1 - mat2
  Mat diff;
  PetscCallAbortWorld(
      MatDuplicate(mat1.getPetscMatrix(), MAT_COPY_VALUES, &diff));
  PetscCallAbortWorld(
      MatAXPY(diff, -1.0, mat2.getPetscMatrix(), DIFFERENT_NONZERO_PATTERN));

  // Compute norms for comparison
  PetscReal norm_diff, norm_ref;
  PetscCallAbortWorld(MatNorm(diff, NORM_FROBENIUS, &norm_diff));
  PetscCallAbortWorld(
      MatNorm(mat2.getPetscMatrix(), NORM_FROBENIUS, &norm_ref));

  bool result = norm_diff < tolerance * (norm_ref + 1.0);

  if (!result) {
    std::cout << "Matrix comparison failed: ||diff||=" << norm_diff
              << ", ||ref||=" << norm_ref << ", tolerance=" << tolerance
              << std::endl;
  }

  PetscCallAbortWorld(MatDestroy(&diff));
  return result;
}

SparseMatrix::~SparseMatrix() {
  PetscCallAbortWorld(MatDestroy(&m_petsc_matrix));
}

}  // namespace la
}  // namespace vulpes
