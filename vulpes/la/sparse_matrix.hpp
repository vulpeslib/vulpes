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
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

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

#include <Eigen/Dense>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/la/petsc_utils.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

namespace vulpes {
namespace la {

enum DataLayout { ColumnMajor, RowMajor };

class SparseMatrix {
  static_assert(std::is_same_v<double, PetscScalar>);

 public:
  enum Type { Plain, IntelMKL, AcceleratedSIMD, Vectorized, Block };

  /**
   * @brief Construct a SparseMatrix based on a DofHandler's sparsity pattern
   *
   * @param dof_handler The DofHandler providing the sparsity pattern
   * @param type The type of the matrix (Plain, Block, etc.)
   * @param block_size The block size for Block type matrices
   * @param aij_block_size Block size of the rows and columns of a non-Block
   * matrix (e.g. the dofs of a DG cell): the storage stays AIJ, the blocks are
   * used by GAMG (aggregation of whole blocks) and PBJACOBI
   */
  template <typename DofHandler>
  explicit SparseMatrix(
      const DofHandler& dof_handler,
      Type type = Plain,
      PetscInt block_size = 1,
      PetscInt aij_block_size = 1) {
    static_assert(std::is_same_v<typename DofHandler::index_t, PetscInt>);
    init(dof_handler, type, block_size, aij_block_size);
  }

  /// @brief Construct a SparseMatrix by duplicating another SparseMatrix
  /// @param other The SparseMatrix to duplicate
  /// @param duplicate_options Copy options (sparsity pattern, values, etc.)
  SparseMatrix(const SparseMatrix& other, MatDuplicateOption duplicate_options);
  /// @brief Construct a SparseMatrix with given local and global sizes
  /// @param loc_size The local number of rows
  /// @param glob_size The global number of rows
  /// @param type The type of the matrix (Plain, Block, etc.)
  SparseMatrix(PetscInt loc_size, PetscInt glob_size, Type type = Plain);

  SparseMatrix& operator=(const SparseMatrix& other) = delete;
  SparseMatrix(const SparseMatrix&) = delete;
  SparseMatrix(SparseMatrix&&) = delete;
  SparseMatrix& operator=(SparseMatrix&&) = delete;

  /**
   * @brief Initialize the SparseMatrix based on a DofHandler's sparsity pattern
   *
   * @param dof_handler The DofHandler providing the sparsity pattern
   * @param type The type of the matrix (Plain, Block, etc.)
   * @param block_size The block size for Block type matrices
   * @param aij_block_size Block size of the rows and columns of a non-Block
   * matrix, see the constructor
   */
  template <typename DofHandler>
  void init(
      const DofHandler& dof_handler,
      Type type = Plain,
      PetscInt block_size = 1,
      PetscInt aij_block_size = 1) {
    PetscCheckAbort(
        block_size == 1 || type == Block, PETSC_COMM_WORLD,
        PETSC_ERR_ARG_INCOMP,
        "block size != 1 available only with block type matrices");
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
    if (type == Block) {
      PetscCallAbortWorld(MatSetBlockSize(m_petsc_matrix, block_size));
    }
    if (aij_block_size != 1) {
      // n_loc differs between ranks: reduce the check so that all the ranks
      // abort together instead of hanging in MatSetSizes
      int bad =
          aij_block_size < 1 || type == Block || n_loc % aij_block_size != 0;
      MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_LOR, PETSC_COMM_WORLD);
      if (bad) {
        pcout << "ERROR: aij_block_size must be positive, divide the local "
              << "number of rows on every rank and is not available with "
              << "Block type matrices" << std::endl;
        MPI_Abort(PETSC_COMM_WORLD, -1);
      }
      // must be set before the sizes: the block size of a layout cannot be
      // changed once it is set up
      PetscCallAbortWorld(
          MatSetBlockSizes(m_petsc_matrix, aij_block_size, aij_block_size));
    }
    setMatrixSizes(n_loc * block_size, n_glob * block_size);

    if (DofHandler::parallel && (!dof_handler.hasRenumbering())) {
      // if we do not have MPI renumbering, we do not know the sparsity pattern
      pcout << "WARNING: SparseMatrix without renumberMpiSubdomainWise() is "
               "not preallocated, assembly will be slow"
            << std::endl;
      return;
    }
    std::vector<PetscInt> dnn(n_loc, 0), onn(n_loc, 0);
    computePreallocationData(dof_handler, dof_begin, dof_end, dnn, onn);
    allocateMatrix(type, dnn, onn, block_size);
  }

  /// @brief Finalize the assembly of the matrix by doing intracommunication
  void compress();

  /// @brief Set all entries to zero, keeping the nonzero pattern
  void zero();

  /// @brief Print the matrix to standard output
  void print() const;

  /// @brief Save the matrix to a file
  /// @param filename The name of the file
  /// @param matname The name of the matrix inside the file
  /// @param format The format to use for saving
  void save(
      const std::string& filename,
      const std::string& matname = "",
      PetscViewerFormat format = PETSC_VIEWER_ASCII_MATLAB) const;

  /// @brief Save the matrix to a file in binary format
  /// @param filename The name of the file
  /// @param matname The name of the matrix inside the file
  void saveBinary(
      const std::string& filename, const std::string& matname = "") const;

  /// @brief Get the size of the matrix as an array [rows, cols]
  std::array<PetscInt, 2> getSize() const;

  /// @brief Get the block size of the matrix
  PetscInt getBlockSize() const;

  /// @brief Copy the contents of another SparseMatrix into this one
  void copy(
      const la::SparseMatrix& src,
      MatStructure str = DIFFERENT_NONZERO_PATTERN);

  /// @brief Insert a single value into the matrix
  void insertValue(
      PetscScalar value, PetscInt i, PetscInt j, InsertMode mode = ADD_VALUES);
  
  /// @brief Set all the entries to zero, keeping the nonzero pattern
  void zero();

  /**
   * @brief Insert a sub matrix into the matrix
   *
   * @param loc_mat Pointer to the local matrix values
   * @param idxs_row Pointer to the row indices
   * @param idxs_col Pointer to the column indices
   * @param n_loc Number of local rows/columns
   * @param orientation Data layout of the local matrix (ColumnMajor or
   * RowMajor)
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValues(
      const PetscScalar* loc_mat,
      const PetscInt* idxs_row,
      const PetscInt* idxs_col,
      PetscInt n_loc,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert a sub matrix into the matrix
   *
   * @param loc_mat Eigen reference to the local matrix values
   * @param idxs_row_col Row and column indices (same for both)
   * @param orientation Data layout of the local matrix (ColumnMajor or
   * RowMajor)
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValues(
      const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>&
          idxs_row_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert a sub matrix into the matrix
   *
   * @param loc_mat Eigen reference to the local matrix values
   * @param idxs_row Row indices
   * @param idxs_col Column indices
   * @param orientation Data layout of the local matrix (ColumnMajor or
   * RowMajor)
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValues(
      const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_row,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert a blocked sub matrix into the matrix
   *
   * @param loc_mat Pointer to the local matrix values (it must have size
   * [block_size * n_loc, block_size * n_loc])
   * @param idxs_row Pointer to the row indices
   * @param idxs_col Pointer to the column indices
   * @param n_loc Number of local rows/columns (in blocks)
   * @param orientation Data layout of the local matrix (ColumnMajor or
   * RowMajor)
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValuesBlocked(
      const PetscScalar* loc_mat,
      const PetscInt* idxs_row,
      const PetscInt* idxs_col,
      PetscInt n_loc,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert a blocked sub matrix into the matrix
   *
   * @param loc_mat Eigen reference to the local matrix values (it must have
   * size [block_size * n_loc, block_size * n_loc])
   * @param idxs_row_col Row and column indices (same for both)
   * @param orientation Data layout of the local matrix (ColumnMajor or
   * RowMajor)
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValuesBlocked(
      const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>&
          idxs_row_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  /**
   * @brief Insert a blocked sub matrix into the matrix
   *
   * @param loc_mat Eigen reference to the local matrix values (it must have
   * size [block_size * n_loc, block_size * n_loc])
   * @param idxs_row Row indices
   * @param idxs_col Column indices
   * @param orientation Data layout of the local matrix (ColumnMajor or
   * RowMajor)
   * @param mode Insertion mode (ADD_VALUES or INSERT_VALUES)
   */
  void insertValuesBlocked(
      const Eigen::Ref<const Eigen::MatrixXd>& loc_mat,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_row,
      const datastructure::CrsMap<PetscInt, PetscInt>::RowView<false>& idxs_col,
      DataLayout orientation = ColumnMajor,
      InsertMode mode = ADD_VALUES);

  /// Convert the sparse matrix to a dense Eigen matrix
  /// @note In parallel only the rows owned by this rank are filled.
  Eigen::MatrixXd toEigenDense() const;
  /// Get the underlying PETSc matrix
  const auto& getPetscMatrix() const { return m_petsc_matrix; }
  /// Get the underlying PETSc matrix (non-const)
  auto& getPetscMatrix() { return m_petsc_matrix; }
  /// Get the local and global sizes of the matrix
  std::pair<PetscInt, PetscInt> getMatrixSizes() const;

  /// Get the norm of the matrix
  PetscReal norm(NormType normType = NORM_FROBENIUS) const;
  void vmult(const Vector& in, Vector& out) const;
  void vmultT(const Vector& in, Vector& out) const;
  void vmultAdd(const Vector& in_mult, const Vector& in_add, Vector& out) const;
  void vmultTAdd(
      const Vector& in_mult, const Vector& in_add, Vector& out) const;

  // Matrix products C = A B, C = A B^T, C = A^T B. MAT_INITIAL_MATRIX
  // replaces the matrix held by C, which may be A or B; MAT_REUSE_MATRIX needs
  // C from a previous call of the same product
  void matMult(
      const SparseMatrix& B,
      SparseMatrix& C,
      MatReuse reuse = MAT_INITIAL_MATRIX,
      PetscReal fill = PETSC_DETERMINE) const;
  void matMultTranspose(
      const SparseMatrix& B,
      SparseMatrix& C,
      MatReuse reuse = MAT_INITIAL_MATRIX,
      PetscReal fill = PETSC_DETERMINE) const;
  void transposeMatMult(
      const SparseMatrix& B,
      SparseMatrix& C,
      MatReuse reuse = MAT_INITIAL_MATRIX,
      PetscReal fill = PETSC_DETERMINE) const;

  // Add a method to perform MatAXPY
  void addScaledMatrix(
      const SparseMatrix& other,
      PetscScalar scale,
      MatStructure str = UNKNOWN_NONZERO_PATTERN);

  /// @brief Pin a degree of freedom to enforce a constraint
  /// This performs symmetric elimination: sets row and column of the specified
  /// DOF to zero, except the diagonal which is set to 1.0. This removes a DOF
  /// from the system and is useful for enforcing Dirichlet BCs or removing null
  /// space (e.g., constant modes in periodic problems).
  /// The corresponding RHS entry should be set to the desired value.
  /// @note Before calling this method, the matrix object must be in compressed
  /// state, e.g. by means of SparseMatrix::compress().
  /// @param dof_idx The global index of the DOF to pin
  /// @param value The diagonal value to set (default 1.0)
  void pinDof(PetscInt dof_idx, PetscScalar value = 1.0);

  /// @brief Attach a near null space to the matrix, used by algebraic
  /// multigrid preconditioners (e.g. GAMG) to build the coarse spaces.
  /// @param v Vector spanning the near null space (e.g. the coefficients of
  /// the constant function for the Laplacian); it is copied and normalized
  /// @note Call it before LinearSolver::setOperators()
  void setNearNullSpace(const Vector& v);

  /// @brief Static function that compares two sparse matrices for equality
  /// within a given tolerance.
  /// @param mat1 First matrix
  /// @param mat2 Second matrix
  /// @param tolerance Tolerance for comparison
  /// @return True if matrices are equal within the given tolerance, false
  /// otherwise
  static bool compareSparseMatrices(
      const SparseMatrix& mat1,
      const SparseMatrix& mat2,
      double tolerance = 1e-12);

  ~SparseMatrix();

 protected:
  // Protected constructor for wrapping an existing PETSc matrix
  explicit SparseMatrix(Mat existing_matrix)
      : m_petsc_matrix(existing_matrix) {}
  // Matrix creation and setup methods
  void createMatrix(Type type);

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
