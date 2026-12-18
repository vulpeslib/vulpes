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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Tommaso Vaccari <tommaso.vaccari@mail.polimi.it>

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <numeric>

#include "vulpes/polynomials/polynomial1d.hpp"

namespace vulpes {
namespace polynomial {
TEST(PolynomialTest, PolynomialInteger) {
  const Polynomial<int> p1({3, 0, 2});  // 3 + 0x + 2x^2
  const Polynomial<int> p2({1, 1});     // 1 + 1x
  const Polynomial<int> sum = p1 + p2;
  const Polynomial<int> diff = p1 - p2;
  const Polynomial<int> prod = p1 * p2;
  const Polynomial<int> ex_sum({4, 1, 2});
  const Polynomial<int> ex_diff({2, -1, 2});
  const Polynomial<int> ex_prod({3, 3, 2, 2});
  const Polynomial<int> ex_der({0, 4});

  EXPECT_EQ(sum, ex_sum);
  EXPECT_EQ(diff, ex_diff);
  EXPECT_EQ(prod, ex_prod);
  EXPECT_EQ(p1.derivative(), ex_der);
  EXPECT_EQ(p1.derivative().derivative().derivative(), Polynomial<int>{});
  EXPECT_EQ(Polynomial<int>(std::vector<int>{0}), Polynomial<int>{});
}

TEST(PolynomialTest, PolynomialRational) {
  const Polynomial<mpq_class> p1({3, 0, 2});  // 3 + 0x + 2x^2
  const Polynomial<mpq_class> p2({1, 1});     // 1 + 1x
  const Polynomial<mpq_class> div = p1 / p2;
  const Polynomial<mpq_class> mod = p1 % p2;
  const Polynomial<mpq_class> ex_div({-2, 2});
  const Polynomial<mpq_class> ex_mod(std::vector<mpq_class>{5});
  const Polynomial<mpq_class> ex_primitive({0, 3, 0, mpq_class(2, 3)});

  EXPECT_EQ(div, ex_div);
  EXPECT_EQ(mod, ex_mod);
  EXPECT_EQ(p1.primitive(), ex_primitive);
}

// Dividing by a constant polynomial should terminate
// and produce the correct quotient and remainder.
TEST(PolynomialTest, DivisionByConstantTerminates) {
  const Polynomial<mpq_class> p({3, 0, 2});  // 3 + 0x + 2x^2
  const Polynomial<mpq_class> c(std::vector<mpq_class>{2});

  const Polynomial<mpq_class> ex_div({mpq_class(3, 2), 0, 1});
  const Polynomial<mpq_class> zero(std::vector<mpq_class>{0});

  EXPECT_EQ(p / c, ex_div);
  EXPECT_EQ(p % c, zero);

  // zero numerator
  EXPECT_EQ(zero / c, zero);
  EXPECT_EQ(zero % c, zero);
}

TEST(PolynomialTest, PolynomialLegendre) {
  const Polynomial<mpq_class> p0(std::vector<mpq_class>{1});
  const Polynomial<mpq_class> p1({0, 1});
  const Polynomial<mpq_class> p2({mpq_class(-1, 2), 0, mpq_class(3, 2)});
  const Polynomial<mpq_class> p3({0, mpq_class(-3, 2), 0, mpq_class(5, 2)});
  const Polynomial<mpq_class> p4(
      {mpq_class(3, 8), 0, mpq_class(-15, 4), 0, mpq_class(35, 8)});
  const auto legendre = buildLegendrePolynomials<mpq_class>(8);
  EXPECT_EQ(legendre[0], p0);
  EXPECT_EQ(legendre[1], p1);
  EXPECT_EQ(legendre[2], p2);
  EXPECT_EQ(legendre[3], p3);
  EXPECT_EQ(legendre[4], p4);
}

}  // namespace polynomial
}  // namespace vulpes
