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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <set>
#include <vector>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/polynomials/monomial.hpp"

namespace vulpes {
namespace monomial {

TEST(MonomialTest, IdxGen2D) {
  constexpr std::array<uint32_t, 2> m0 = {0, 0};
  constexpr std::array<uint32_t, 2> m1 = {1, 0};
  constexpr std::array<uint32_t, 2> m2 = {0, 1};
  constexpr std::array<uint32_t, 2> m3 = {2, 0};
  constexpr std::array<uint32_t, 2> m4 = {1, 1};
  constexpr std::array<uint32_t, 2> m5 = {0, 2};
  constexpr std::array<uint32_t, 2> m6 = {3, 0};
  constexpr std::array<uint32_t, 2> m7 = {2, 1};
  constexpr std::array<uint32_t, 2> m8 = {1, 2};
  constexpr std::array<uint32_t, 2> m9 = {0, 3};
  EXPECT_EQ(getMonomial2D<uint32_t>(0), m0);
  EXPECT_EQ(getMonomial2D<uint32_t>(1), m1);
  EXPECT_EQ(getMonomial2D<uint32_t>(2), m2);
  EXPECT_EQ(getMonomial2D<uint32_t>(3), m3);
  EXPECT_EQ(getMonomial2D<uint32_t>(4), m4);
  EXPECT_EQ(getMonomial2D<uint32_t>(5), m5);
  EXPECT_EQ(getMonomial2D<uint32_t>(6), m6);
  EXPECT_EQ(getMonomial2D<uint32_t>(7), m7);
  EXPECT_EQ(getMonomial2D<uint32_t>(8), m8);
  EXPECT_EQ(getMonomial2D<uint32_t>(9), m9);

  std::set<std::array<uint32_t, 2>> old_monomials;
  for (std::size_t i = 1; i < 1000; ++i) {
    const auto monomial = getMonomial2D<uint32_t>(i);
    uint32_t sum = 0;
    for (std::size_t j = 0; j < 2; ++j) {
      sum += monomial[j];
    }
    EXPECT_LE(sum * (sum + 1) / 2, i);
    EXPECT_LT(i, (sum + 1) * (sum + 2) / 2);

    const auto it = old_monomials.find(monomial);
    EXPECT_TRUE(it == old_monomials.cend());
    old_monomials.insert(monomial);
  }
}

TEST(MonomialTest, IdxGen3D) {
  constexpr std::array<uint32_t, 3> m0 = {0, 0, 0};
  constexpr std::array<uint32_t, 3> m1 = {1, 0, 0};
  constexpr std::array<uint32_t, 3> m2 = {0, 1, 0};
  constexpr std::array<uint32_t, 3> m3 = {0, 0, 1};
  constexpr std::array<uint32_t, 3> m4 = {2, 0, 0};
  constexpr std::array<uint32_t, 3> m5 = {1, 1, 0};
  constexpr std::array<uint32_t, 3> m6 = {1, 0, 1};
  constexpr std::array<uint32_t, 3> m7 = {0, 2, 0};
  constexpr std::array<uint32_t, 3> m8 = {0, 1, 1};
  constexpr std::array<uint32_t, 3> m9 = {0, 0, 2};
  EXPECT_EQ(getMonomial3D<uint32_t>(0), m0);
  EXPECT_EQ(getMonomial3D<uint32_t>(1), m1);
  EXPECT_EQ(getMonomial3D<uint32_t>(2), m2);
  EXPECT_EQ(getMonomial3D<uint32_t>(3), m3);
  EXPECT_EQ(getMonomial3D<uint32_t>(4), m4);
  EXPECT_EQ(getMonomial3D<uint32_t>(5), m5);
  EXPECT_EQ(getMonomial3D<uint32_t>(6), m6);
  EXPECT_EQ(getMonomial3D<uint32_t>(7), m7);
  EXPECT_EQ(getMonomial3D<uint32_t>(8), m8);
  EXPECT_EQ(getMonomial3D<uint32_t>(9), m9);

  std::set<std::array<uint32_t, 3>> old_monomials;
  for (std::size_t i = 1; i < 1000; ++i) {
    const auto monomial = getMonomial3D<uint32_t>(i);
    uint32_t sum = 0;
    for (std::size_t j = 0; j < 3; ++j) {
      sum += monomial[j];
    }
    EXPECT_LE(sum * (sum + 1) * (sum + 2) / 6, i);
    EXPECT_LT(i, (sum + 1) * (sum + 2) * (sum + 3) / 6);

    const auto it = old_monomials.find(monomial);
    EXPECT_TRUE(it == old_monomials.cend());
    old_monomials.insert(monomial);
  }
}

TEST(MonomialTest, DerivativeNonScaled) {
  constexpr std::size_t Dim = 2;
  std::array<std::size_t, Dim> exponents = {3, 2};
  double coefficient = 5.0;

  Monomial<Dim, std::size_t, double, false> monomial(exponents, coefficient);
  auto derivative = monomial.derivative(0);

  EXPECT_EQ(
      derivative.evaluate(Eigen::Vector2d(2.0, 3.0)),
      coefficient * exponents[0] * std::pow(2.0, exponents[0] - 1) *
          std::pow(3.0, exponents[1]));
}

TEST(MonomialTest, GradientNonScaled) {
  constexpr std::size_t Dim = 2;
  std::array<std::size_t, Dim> exponents = {2, 3};
  double coefficient = 4.0;

  Monomial<Dim, std::size_t, double, false> monomial(exponents, coefficient);
  auto gradient = monomial.gradient();

  for (std::size_t i = 0; i < Dim; ++i) {
    EXPECT_EQ(
        gradient[i].evaluate(Eigen::Vector2d(1.0, 1.0)),
        coefficient * exponents[i] * std::pow(1.0, exponents[i] - 1));
  }
}

// Test for scaled monomials
TEST(MonomialTest, DefaultConstructorScaled) {
  constexpr std::size_t Dim = 3;
  Monomial<Dim, std::size_t, double, true> monomial;
  EXPECT_TRUE(monomial.empty());
}

TEST(MonomialTest, CoefficientConstructorScaled) {
  constexpr std::size_t Dim = 3;
  double coefficient = 3.5;
  Monomial<Dim, std::size_t, double, true> monomial(coefficient);

  EXPECT_FALSE(monomial.empty());
  EXPECT_EQ(monomial.evaluate(Eigen::Vector3d::Zero()), coefficient);
}

TEST(MonomialTest, FullConstructorScaled) {
  constexpr std::size_t Dim = 2;
  std::array<std::size_t, Dim> exponents = {1, 1};
  double coefficient = 2.0;
  double scaling = 0.5;
  std::array<std::size_t, Dim> translation = {1, 1};

  Monomial<Dim, std::size_t, double, true> monomial(
      exponents, coefficient, scaling, translation);

  Eigen::Vector2d point(3.0, 3.0);
  double x0 = (point[0] - translation[0]) * scaling;
  double x1 = (point[1] - translation[1]) * scaling;

  EXPECT_EQ(monomial.evaluate(point), coefficient * x0 * x1);
}

TEST(MonomialTest, DerivativeScaled) {
  constexpr std::size_t Dim = 2;
  std::array<std::size_t, Dim> exponents = {2, 1};
  double coefficient = 5.0;
  double scaling = 0.5;
  std::array<std::size_t, Dim> translation = {0, 1};

  Monomial<Dim, std::size_t, double, true> monomial(
      exponents, coefficient, scaling, translation);
  auto derivative = monomial.derivative(0);

  Eigen::Vector2d point(2.0, 2.0);
  double x0 = (point[0] - translation[0]) * scaling;
  double x1 = (point[1] - translation[1]) * scaling;

  double expected_value =
      coefficient * exponents[0] * std::pow(x0, exponents[0] - 1) * x1;

  EXPECT_EQ(derivative.evaluate(point), expected_value);
}

TEST(MonomialTest, GradientScaled) {
  constexpr std::size_t Dim = 2;
  std::array<std::size_t, Dim> exponents = {2, 3};
  double coefficient = 4.0;
  double scaling = 1.0;
  std::array<std::size_t, Dim> translation = {0, 0};

  Monomial<Dim, std::size_t, double, true> monomial(
      exponents, coefficient, scaling, translation);
  auto gradient = monomial.gradient();

  Eigen::Vector2d point(1.0, 1.0);
  for (std::size_t i = 0; i < Dim; ++i) {
    EXPECT_EQ(
        gradient[i].evaluate(point),
        coefficient * exponents[i] * std::pow(point[i], exponents[i] - 1));
  }
}

TEST(MonomialTest, CastScaled) {
  constexpr std::size_t Dim = 2;
  std::array<std::size_t, Dim> exponents = {1, 2};
  std::array<std::size_t, Dim> translation = {1, 0};

  Monomial<Dim, std::size_t, double, true> monomial(
      exponents, 2.0, 0.5, translation);
  const auto monomial_f = monomial.to<float>();

  // (5 - 1) * 0.5 = 2 and (4 - 0) * 0.5 = 2, so the value is 2 * 2 * 2^2
  EXPECT_EQ(monomial.evaluate(Eigen::Vector2d(5.0, 4.0)), 16.0);
  EXPECT_EQ(monomial_f.evaluate(Eigen::Vector2f(5.0f, 4.0f)), 16.0f);
}

TEST(MonomialTest, EnumerationMatchesDatastructure2D) {
  constexpr std::size_t dim = 2;
  constexpr std::size_t p = 10;
  using DataType =
      datastructure::SimplexDataView<dim, true, std::size_t, std::size_t>;
  std::vector<std::size_t> idxs(vmath::binomial(p + dim, dim));
  std::iota(idxs.begin(), idxs.end(), 0);
  DataType datastruct(idxs.data(), p + 1);
  EXPECT_EQ(datastruct.numel(), idxs.size());
  for (std::size_t i = 0; i < idxs.size(); ++i) {
    const auto cart_idx = getMonomial<dim, std::size_t>(i);
    EXPECT_EQ(i, datastruct(cart_idx[0], cart_idx[1]));
  }
}

TEST(MonomialTest, EnumerationMatchesDatastructure3D) {
  constexpr std::size_t dim = 3;
  constexpr std::size_t p = 10;
  using DataType =
      datastructure::SimplexDataView<dim, true, std::size_t, std::size_t>;
  std::vector<std::size_t> idxs(vmath::binomial(p + dim, dim));
  std::iota(idxs.begin(), idxs.end(), 0);
  DataType datastruct(idxs.data(), p + 1);
  EXPECT_EQ(datastruct.numel(), idxs.size());
  for (std::size_t i = 0; i < idxs.size(); ++i) {
    const auto cart_idx = getMonomial<dim, std::size_t>(i);
    EXPECT_EQ(i, datastruct(cart_idx[0], cart_idx[1], cart_idx[2]));
  }
}

TEST(MonomialTest, LinearIndex2D) {
  constexpr std::size_t idx_max = 1000;
  for (std::size_t i = 0; i < idx_max; ++i) {
    EXPECT_EQ(i, getLinearIndex(getMonomial2D<std::size_t>(i)));
  }
}

TEST(MonomialTest, LinearIndex3D) {
  constexpr std::size_t idx_max = 1000;
  for (std::size_t i = 0; i < idx_max; ++i) {
    EXPECT_EQ(i, getLinearIndex(getMonomial3D<std::size_t>(i)));
  }
}

}  // namespace monomial
}  // namespace vulpes
