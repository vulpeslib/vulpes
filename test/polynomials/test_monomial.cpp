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

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>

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

TEST(MonomialTest, ScaledMonomial) {
  Monomial<2, std::size_t, double, true> scaled_monomial;
  Monomial<2, std::size_t, double, false> monomial;

  std::cout << sizeof(scaled_monomial) << std::endl;
  std::cout << sizeof(monomial) << std::endl;

  const auto g = monomial.gradient();
  // TODO
}
}  // namespace monomial
}  // namespace vulpes
