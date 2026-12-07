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

// LinearSolver::applyPreconditioner: with an LU preconditioner it solves the
// system, also before any solve(), and gives the PrecondOnly solve() result.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {

TEST(LinearSolver, ApplyPreconditionerMatchesSolve) {
  constexpr PetscInt n = 3;
  Eigen::MatrixXd a(n, n);
  a << 4, 1, 0, 1, 3, -1, 0, 2, 5;
  Eigen::VectorXd b(n);
  b << 1, -2, 3;

  la::SparseMatrix A(n, n);
  for (PetscInt i = 0; i < n; ++i) {
    for (PetscInt j = 0; j < n; ++j) {
      A.insertValue(a(i, j), i, j, INSERT_VALUES);
    }
  }
  A.compress();
  la::Vector rhs({n, n}), x_apply({n, n}), x_solve({n, n});
  for (PetscInt i = 0; i < n; ++i) {
    rhs.setValue(i, b(i));
  }
  rhs.compress();

  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.applyPreconditioner(rhs, x_apply);
  solver.solve(rhs, x_solve);

  const Eigen::VectorXd exact = a.partialPivLu().solve(b);
  EXPECT_LT((x_apply.toEigenMap() - exact).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_LT(
      (x_apply.toEigenMap() - x_solve.toEigenMap()).cwiseAbs().maxCoeff(),
      1e-14);
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}
