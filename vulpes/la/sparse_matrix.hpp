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
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vulpes/la/petsc_utils.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace la {

enum DataLayout { ColumnMajor, RowMajor };

class SparseMatrix {
  static_assert(std::is_same_v<double, PetscScalar>);

 public:
  enum Type { Plain, IntelMKL, AcceleratedSIMD, Vectorized, Block };

  template <typename DofHandler>
  explicit SparseMatrix(
      const DofHandler& dof_handler,
      Type type = Plain,
      PetscInt block_size = 1) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    init(dof_handler, type, block_size);
  }

  SparseMatrix(const SparseMatrix& other, MatDuplicateOption duplicate_options);
  SparseMatrix(PetscInt loc_size, PetscInt glob_size, Type type = Plain);

  SparseMatrix& operator=(const SparseMatrix& other) = delete;
  SparseMatrix(const SparseMatrix&) = delete;
  SparseMatrix(SparseMatrix&&) = delete;
  SparseMatrix& operator=(SparseMatrix&&) = delete;

  template <typename DofHandler>
  void init(
      const DofHandler& dof_handler,
      Type type = Plain,
      PetscInt block_size = 1) {
    if ((block_size != 1) && (type != Block)) {
      std::cout
          << "ERROR: block size != 1 available only with block type matrices"
          << std::endl;
      std::exit(-1);
    }
    createMatrix(type);

    const PetscInt n_glob = dof_handler.ndofsGlobal();
    PetscInt dof_begin = 0;
    PetscInt dof_end = n_glob;
    if constexpr (DofHandler::parallel) {
      dof_begin = dof_handler.dofOffset()[mpi::rank()];
      dof_end = dof_handler.dofOffset()[mpi::rank() + 1];
    }
    const PetscInt n_loc = dof_end - dof_begin;
    // TODO: check not too imbalanced
    std::cout << "[SparseMatrix::init] own: " << n_loc << "/" << n_glob
              << "@rank:" << mpi::rank() << std::endl;
    if (type == Block) {
      PetscCallAbortWorld(MatSetBlockSize(m_petsc_matrix, block_size));
      setMatrixSizes(PETSC_DECIDE, n_glob);
    }
    setMatrixSizes(n_loc * block_size, n_glob * block_size);

    if (DofHandler::parallel && (!dof_handler.hasRenumbering())) {
      // if we do not have MPI renumbering, we do not know the sparsity pattern
      return;
    }
    std::vector<PetscInt> dnn(n_loc, 0), onn(n_loc, 0);
    computePreallocationData(dof_handler, dof_begin, dof_end, dnn, onn);
    allocateMatrix(type, dnn, onn, block_size);
  }

  void compress();
  void print() const;
  void save(
      const std::string& filename,
      const std::string& matname = "",
      PetscViewerFormat format = PETSC_VIEWER_ASCII_MATLAB) const;

  std::array<PetscInt, 2> getSize() const;

  PetscInt getBlockSize() const;

  void copy(
      const la::SparseMatrix& src,
      MatStructure str = DIFFERENT_NONZERO_PATTERN);

  void insertValue(
      PetscScalar value, PetscInt i, PetscInt j, InsertMode mode = ADD_VALUES);

  void insertValues(
      const PetscScalar* loc_mat,
      const PetscInt* idxs_row,
      const PetscInt* idxs_col,
      PetscInt n_loc,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  void insertValues(
      const Eigen::Map<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>&
          idxs_row_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  void insertValues(
      const Eigen::Map<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_row,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  void insertValuesBlocked(
      const PetscScalar* loc_mat,
      const PetscInt* idxs_row,
      const PetscInt* idxs_col,
      PetscInt n_loc,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  void insertValuesBlocked(
      const Eigen::Map<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>&
          idxs_row_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  void insertValuesBlocked(
      const Eigen::Map<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_row,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  Eigen::MatrixXd toEigenDense() const;
  const auto& getPetscMatrix() const { return m_petsc_matrix; }
  auto& getPetscMatrix() { return m_petsc_matrix; }
  std::pair<PetscInt, PetscInt> getMatrixSizes() const;

  PetscReal norm(NormType normType = NORM_FROBENIUS) const;
  void vmult(const Vector& in, Vector& out) const;
  void vmultT(const Vector& in, Vector& out) const;
  void vmultAdd(const Vector& in_mult, const Vector& in_add, Vector& out) const;
  void vmultTAdd(
      const Vector& in_mult, const Vector& in_add, Vector& out) const;
  // Matrix multiplication operations that create a new matrix
  SparseMatrix matMult(
      const SparseMatrix& B, PetscReal fill = PETSC_DETERMINE) const;
  SparseMatrix matMultTranspose(
      const SparseMatrix& B, PetscReal fill = PETSC_DETERMINE) const;
  SparseMatrix transposeMatMult(
      const SparseMatrix& B, PetscReal fill = PETSC_DETERMINE) const;

  // In-place matrix multiplication operations
  void matMult_(
      const SparseMatrix& B,
      SparseMatrix& C,
      PetscReal fill = PETSC_DETERMINE) const;
  void matMultTranspose_(
      const SparseMatrix& B,
      SparseMatrix& C,
      PetscReal fill = PETSC_DETERMINE) const;
  void transposeMatMult_(
      const SparseMatrix& B,
      SparseMatrix& C,
      PetscReal fill = PETSC_DETERMINE) const;

  // Add a method to perform MatAXPY
  void addScaledMatrix(
      const SparseMatrix& other,
      PetscScalar scale,
      MatStructure str = UNKNOWN_NONZERO_PATTERN);

  ~SparseMatrix();

 protected:
  // Protected constructor for wrapping an existing PETSc matrix
  explicit SparseMatrix(Mat existing_matrix)
      : m_petsc_matrix(existing_matrix) {}
  // Matrix creation and setup methods
  void createMatrix(Type type);

  template <typename DofHandler>
  void setupParallelSizes(
      const DofHandler& dof_handler,
      const PetscInt n_glob,
      PetscInt& dof_begin,
      PetscInt& dof_end) {
    if constexpr (DofHandler::parallel) {
      dof_begin = dof_handler.dofOffset()[mpi::rank()];
      dof_end = dof_handler.dofOffset()[mpi::rank() + 1];
    }
    // TODO: check not too imbalanced
    std::cout << "nloc" << (dof_end - dof_begin) << " rank" << mpi::rank()
              << std::endl;
  }

  void setMatrixSizes(const PetscInt n_loc, const PetscInt n_glob);

  template <typename DofHandler>
  void computePreallocationData(
      const DofHandler& dof_handler,
      const PetscInt dof_begin,
      const PetscInt dof_end,
      std::vector<PetscInt>& dnn,
      std::vector<PetscInt>& onn) {
    for (auto dof_id = dof_begin; dof_id < dof_end; ++dof_id) {
      // assert that the key is in the map
      auto loc_dof_id = dof_id;
      if (DofHandler::parallel) {
        loc_dof_id = dof_handler.getCurrToRefNumbering().at(dof_id);
      }
      const auto sp_row = dof_handler.getSparsityPattern()[loc_dof_id];
      for (const auto glob_dof_nz : sp_row) {
        if (dof_begin <= glob_dof_nz && glob_dof_nz < dof_end) {
          dnn[dof_id - dof_begin]++;
        } else {
          onn[dof_id - dof_begin]++;
        }
      }
    }
  }

  void allocateMatrix(
      Type type,
      const std::vector<PetscInt>& dnn,
      const std::vector<PetscInt>& onn,
      PetscInt block_size);

  Mat m_petsc_matrix;
};

}  // namespace la
}  // namespace vulpes

#endif  // VULPES_LA_SPARSE_MATRIX_HPP_
