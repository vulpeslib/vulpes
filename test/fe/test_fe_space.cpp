// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <Eigen/Dense>

namespace vulpes {

namespace fe {
TEST(FeTest, Test1) {
  using mpc = mpq_class;
  // Define a small 2x2 matrix (A) and a 2x1 vector (b) using GMP rational
  // numbers
  Eigen::Matrix<mpc, 2, 2> A;
  Eigen::Matrix<mpc, 2, 1> b;

  // Initialize matrix A and vector b
  A(0, 0) = mpq_class(2, 1);  // 2/1
  A(0, 1) = mpq_class(3, 1);  // 3/1
  A(1, 0) = mpq_class(1, 1);  // 1/1
  A(1, 1) = mpq_class(2, 1);  // 2/1
  b(0, 0) = mpq_class(5, 1);  // 5/1
  b(1, 0) = mpq_class(3, 1);  // 3/1

  // Solve the linear system Ax = b
  Eigen::Matrix<mpc, 2, 1> x = A.partialPivLu().solve(b);

  // Output the solution
  std::cout << "Solution x:\n";
  std::cout << x << std::endl;
}
}  // namespace fe

}  // namespace vulpes