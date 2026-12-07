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

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace {
constexpr PetscInt n = 3;

void fill(la::SparseMatrix& mat, const Eigen::MatrixXd& values) {
  for (PetscInt i = 0; i < n; ++i) {
    for (PetscInt j = 0; j < n; ++j) {
      mat.insertValue(values(i, j), i, j, INSERT_VALUES);
    }
  }
  mat.compress();
}

void expectEqual(const la::SparseMatrix& mat, const Eigen::MatrixXd& ref) {
  EXPECT_LT((mat.toEigenDense() - ref).cwiseAbs().maxCoeff(), 1e-12);
}
}  // namespace

TEST(SparseMatrix, Products) {
  Eigen::MatrixXd a(n, n), b(n, n);
  a << 1, 2, 0, -1, 3, 4, 2, 0, 5;
  b << 2, -1, 1, 0, 1, 3, 4, 2, -2;
  la::SparseMatrix A(n, n), B(n, n), C(n, n);
  fill(A, a);
  fill(B, b);

  A.matMult(B, C);
  expectEqual(C, a * b);
  A.matMultTranspose(B, C);
  expectEqual(C, a * b.transpose());
  A.transposeMatMult(B, C);
  expectEqual(C, a.transpose() * b);

  // same pattern, new values: recompute into the matrix of the last product
  a(0, 1) = 7;
  fill(A, a);
  A.transposeMatMult(B, C, MAT_REUSE_MATRIX);
  expectEqual(C, a.transpose() * b);

  // the product may replace one of its factors
  A.matMult(A, A);
  expectEqual(A, a * a);
  A.transposeMatMult(B, B);
  expectEqual(B, (a * a).transpose() * b);
}

TEST(SparseMatrix, Scale) {
  Eigen::MatrixXd a(n, n);
  a << 1, 2, 0, -1, 3, 4, 2, 0, 5;
  la::SparseMatrix A(n, n);
  fill(A, a);
  A.scale(-2.0);
  expectEqual(A, -2.0 * a);
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}
