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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>

#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/polynomials/sparse_polynomial.hpp"

namespace vulpes {
namespace polynomial {

TEST(SparsePolynomial, CartesianConstructor) {
  constexpr std::size_t Dim = 2;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  using Mono = monomial::Monomial<Dim, std::size_t, double, false>;

  const Polynomial<double> xx({5, 3, 1});
  const Polynomial<double> yy({11, 7});
  const SparsePoly poly({&xx, &yy});

  SparsePoly polyr;
  polyr += SparsePoly(Mono{{2, 1}, 7});
  polyr += SparsePoly(Mono{{2, 0}, 11});
  polyr += SparsePoly(Mono{{1, 1}, 21});
  polyr += SparsePoly(Mono{{1, 0}, 33});
  polyr += SparsePoly(Mono{{0, 1}, 35});
  polyr += SparsePoly(Mono{{0, 0}, 55});

  EXPECT_EQ(poly, polyr);
}

TEST(SparsePolynomial, Evaluate2D) {
  constexpr std::size_t Dim = 2;
  const Polynomial<double> xx({7, 1, 0});
  const Polynomial<double> yy({2, 0, 3, 1});
  const SparsePolynomial<Dim, std::size_t, double, false> poly({&xx, &yy});

  for (const auto& pt :
       {Eigen::Vector2d{0.1, 0.9}, Eigen::Vector2d{0.7, 0.6},
        Eigen::Vector2d{2.1, 3.2}, Eigen::Vector2d{17., 1.2}}) {
    EXPECT_DOUBLE_EQ(
        poly.evaluate(pt), xx.evaluate(pt[0]) * yy.evaluate(pt[1]));
  }
}

TEST(SparsePolynomial, Evaluate3D) {
  constexpr std::size_t Dim = 3;
  const Polynomial<double> xx({7, 1, 0});
  const Polynomial<double> yy({2, 0, 3, 1});
  const Polynomial<double> zz({5, 2, 1});
  const SparsePolynomial<Dim, std::size_t, double, false> poly({&xx, &yy, &zz});

  for (const auto& pt :
       {Eigen::Vector3d{0.1, 0.9, 0.2}, Eigen::Vector3d{0.7, 0.6, 1.3},
        Eigen::Vector3d{2.1, 3.2, 4.4}, Eigen::Vector3d{17., 1.2, 5.3}}) {
    EXPECT_DOUBLE_EQ(
        poly.evaluate(pt),
        xx.evaluate(pt[0]) * yy.evaluate(pt[1]) * zz.evaluate(pt[2]));
  }
}

TEST(SparsePolynomial, Derivative) {
  constexpr std::size_t Dim = 3;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> xx({7, 1, 0});
  const Polynomial<double> yy({2, 0, 3, 1});
  const Polynomial<double> zz({5, 2, 1});
  const Polynomial<double> dxx = xx.derivative();
  const Polynomial<double> dyy = yy.derivative();
  const Polynomial<double> dzz = zz.derivative();
  const SparsePoly poly({&xx, &yy, &zz});
  const SparsePoly poly_dx({&dxx, &yy, &zz});
  const SparsePoly poly_dy({&xx, &dyy, &zz});
  const SparsePoly poly_dz({&xx, &yy, &dzz});
  EXPECT_EQ(poly.derivative(0), poly_dx);
  EXPECT_EQ(poly.derivative(1), poly_dy);
  EXPECT_EQ(poly.derivative(2), poly_dz);
}

TEST(SparsePolynomial, Gradient) {
  constexpr std::size_t Dim = 3;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> xx({7, 1, 0});
  const Polynomial<double> yy({2, 0, 3, 1});
  const Polynomial<double> zz({5, 2, 1});
  const SparsePoly poly({&xx, &yy, &zz});
  EXPECT_EQ(poly.derivative(0), poly.gradient()[0]);
  EXPECT_EQ(poly.derivative(1), poly.gradient()[1]);
  EXPECT_EQ(poly.derivative(2), poly.gradient()[2]);
}

TEST(SparsePolynomial, SumOperator) {
  constexpr std::size_t Dim = 3;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> xx1({0, 13, 7, 1, 0});
  const Polynomial<double> xx2({19, 2, 0, 3, 1});
  const Polynomial<double> xxr = xx1 + xx2;
  const Polynomial<double> one({1});
  const SparsePoly poly1({&xx1, &one, &one});
  const SparsePoly poly2({&xx2, &one, &one});
  const SparsePoly polyr({&xxr, &one, &one});
  EXPECT_EQ(poly1 + poly2, polyr);
}

TEST(SparsePolynomial, MultOperator) {
  constexpr std::size_t Dim = 3;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> xx1({7, 1, 0});
  const Polynomial<double> yy1({2, 0, 3, 1});
  const Polynomial<double> zz1({5, 2, 1});
  const Polynomial<double> xx2({11, 7, 1, 0});
  const Polynomial<double> yy2({2, 13, 1});
  const Polynomial<double> zz2({5, 2, 1, 7, 4});
  const auto xxr = xx1 * xx2;
  const auto yyr = yy1 * yy2;
  const auto zzr = zz1 * zz2;
  const SparsePoly poly1({&xx1, &yy1, &zz1});
  const SparsePoly poly2({&xx2, &yy2, &zz2});
  const SparsePoly polyr({&xxr, &yyr, &zzr});
  EXPECT_EQ(polyr, poly1 * poly2);
}

TEST(SparsePolynomial, CartesianChangeOfVar1D) {
  constexpr std::size_t Dim = 1;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> poly_1d({1, 2, 3, 5, 7});
  const SparsePoly poly({&poly_1d});

  const auto poly_cartesian = poly.applyCartesianMapping();

  std::mt19937 engine(0);
  std::uniform_real_distribution<double> distribution(-10.0, 10.0);
  for (int i = 0; i < 10; ++i) {
    const double a = distribution(engine);
    const double b = distribution(engine);
    for (int j = 0; j < 10; ++j) {
      const double X = distribution(engine);
      const double X_hat = a * X + b;
      const std::array<double, 3> Xlifted{X, a, b};
      const double eval_original = poly_1d.evaluate(X_hat);
      const double eval_mapped = poly_cartesian.evaluate(Xlifted.data());
      const double toll = 1e-10 * std::max(1.0, std::abs(eval_original));
      EXPECT_NEAR(eval_original, eval_mapped, toll);
    }
  }
}

TEST(SparsePolynomial, CartesianChangeOfVar2D) {
  constexpr std::size_t Dim = 2;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> poly_x({1, 2, 3, 5, 7});
  const Polynomial<double> poly_y({2, 4, 0, 0, 8});
  const SparsePoly poly({&poly_x, &poly_y});

  const auto poly_cartesian = poly.applyCartesianMapping();

  std::mt19937 engine(0);
  std::uniform_real_distribution<double> distribution(-10.0, 10.0);
  for (int i = 0; i < 10; ++i) {
    const double ax = distribution(engine);
    const double ay = distribution(engine);
    const double bx = distribution(engine);
    const double by = distribution(engine);
    for (int j = 0; j < 10; ++j) {
      const std::array<double, 2> XY = {
          distribution(engine), distribution(engine)};
      const std::array<double, 2> XY_hat = {ax * XY[0] + bx, ay * XY[1] + by};
      const std::array<double, 6> XYlifted{XY[0], XY[1], ax, ay, bx, by};
      const double eval_original = poly.evaluate(XY_hat.data());
      const double eval_mapped = poly_cartesian.evaluate(XYlifted.data());
      const double toll = 1e-10 * std::max(1.0, std::abs(eval_original));
      EXPECT_NEAR(eval_original, eval_mapped, toll);
    }
  }
}

TEST(SparsePolynomial, CartesianChangeOfVar3D) {
  constexpr std::size_t Dim = 3;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, double, false>;
  const Polynomial<double> poly_x({1, 2, 3, 5, 7});
  const Polynomial<double> poly_y({2, 4, 0, 0, 8});
  const Polynomial<double> poly_z({1, 1, 0, 3, 9});
  const SparsePoly poly({&poly_x, &poly_y, &poly_z});

  const auto poly_cartesian = poly.applyCartesianMapping();

  std::mt19937 engine(0);
  std::uniform_real_distribution<double> distribution(-2.0, 2.0);
  for (int i = 0; i < 10; ++i) {
    const double ax = distribution(engine);
    const double ay = distribution(engine);
    const double az = distribution(engine);
    const double bx = distribution(engine);
    const double by = distribution(engine);
    const double bz = distribution(engine);
    for (int j = 0; j < 10; ++j) {
      const std::array<double, Dim> X = {
          distribution(engine), distribution(engine), distribution(engine)};
      const std::array<double, Dim> X_hat = {
          ax * X[0] + bx, ay * X[1] + by, az * X[2] + bz};
      const std::array<double, 3 * Dim> Xlifted{X[0], X[1], X[2], ax, ay,
                                                az,   bx,   by,   bz};
      const double eval_original = poly.evaluate(X_hat.data());
      const double eval_mapped = poly_cartesian.evaluate(Xlifted.data());
      const double toll = std::max(1e-15, 1e-7 * std::abs(eval_original));
      EXPECT_NEAR(eval_original, eval_mapped, toll);
    }
  }
}

TEST(SparsePolynomial, CartesianChangeOfVar3DInt) {
  using coeff_t = std::int64_t;
  constexpr std::size_t Dim = 3;
  using SparsePoly = SparsePolynomial<Dim, std::size_t, coeff_t, false>;
  const Polynomial<coeff_t> poly_x({1, 2, 3, 5, 7});
  const Polynomial<coeff_t> poly_y({2, 4, 0, 0, 8});
  const Polynomial<coeff_t> poly_z({1, 1, 0, 3, 0, 9});
  const SparsePoly poly({&poly_x, &poly_y, &poly_z});

  const auto poly_cartesian = poly.applyCartesianMapping();

  std::mt19937 engine(0);
  std::uniform_int_distribution<coeff_t> distribution(-2, 2);
  for (int i = 0; i < 10; ++i) {
    const coeff_t ax = distribution(engine);
    const coeff_t ay = distribution(engine);
    const coeff_t az = distribution(engine);
    const coeff_t bx = distribution(engine);
    const coeff_t by = distribution(engine);
    const coeff_t bz = distribution(engine);
    for (int j = 0; j < 10; ++j) {
      const std::array<coeff_t, Dim> X = {
          distribution(engine), distribution(engine), distribution(engine)};
      const std::array<coeff_t, Dim> X_hat = {
          ax * X[0] + bx, ay * X[1] + by, az * X[2] + bz};
      const std::array<coeff_t, 3 * Dim> Xlifted{X[0], X[1], X[2], ax, ay,
                                                 az,   bx,   by,   bz};
      const coeff_t eval_original = poly.evaluate(X_hat.data());
      const coeff_t eval_mapped = poly_cartesian.evaluate(Xlifted.data());
      EXPECT_EQ(eval_original, eval_mapped);
    }
  }
}

}  // namespace polynomial
}  // namespace vulpes
