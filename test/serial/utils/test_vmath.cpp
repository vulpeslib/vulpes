// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include <gmp.h>
#include <gmpxx.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <limits>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace vmath {
TEST(VMathTest, PowTest) {
  EXPECT_EQ(ipow(0, 0), 1);
  EXPECT_EQ(upow(0, 0U), 1);
  EXPECT_EQ(upow(2, 11U), 2048UL);
  EXPECT_EQ(ipow(2.0, -1), 0.5);
  EXPECT_EQ(ipow(2.0, -2), 0.25);
}

TEST(VMathTest, AbsTest) {
  EXPECT_EQ(abs(1), 1);
  EXPECT_EQ(abs(-1), 1);
  EXPECT_EQ(abs<mpf_class>(mpf_class(-1)), mpf_class(1));
  EXPECT_EQ(abs<mpf_class>(mpq_class(-1)), mpq_class(1));
}

TEST(VMathTest, PiTest) {
  EXPECT_EQ(pi<float>(), 3.141592653F);
  EXPECT_EQ(pi<double>(), 3.14159265358979323);
  mpf_set_default_prec(256);
  EXPECT_EQ(
      pi<mpf_class>(),
      mpf_class(
          "3."
          "14159265358979323846264338327950288419716939937510582097494459230781"
          "6406286208998628034825342117067982148086513282306647093844609550582"
          "2"));
}

TEST(VMathTest, EpsTest) {
  EXPECT_EQ(epsilon<double>(), std::numeric_limits<double>::epsilon());
  EXPECT_EQ(epsilon<float>(), std::numeric_limits<float>::epsilon());
  mpf_set_default_prec(256);
  EXPECT_TRUE(
      abs(epsilon<mpf_class>() - mpf_class("1e-64")) <  // NOLINT
      mpf_class("1e-128"));
}

TEST(VMathTest, PrecisionTest) {
  EXPECT_EQ(precision(0.0), 64UL);
  EXPECT_EQ(precision(0.0F), 32UL);
  mpf_set_default_prec(256);
  EXPECT_EQ(precision(mpf_class(0)), 256UL);
}

TEST(VMathTest, CastTest) {
  const float float_x = to<float, double>(1.0);
  EXPECT_EQ(float_x, 1.0F);
  const std::size_t sizet_x = to<std::size_t, double>(1.9);
  EXPECT_EQ(sizet_x, 1UL);
  const mpf_class mpf_x = to<mpf_class, double>(1.0);
  EXPECT_EQ(mpf_x, mpf_class(1.0));
  const double double_x = to<double, mpf_class>(mpf_class(1.0));
  EXPECT_EQ(double_x, 1.0);
}

TEST(VMathTest, NewellNormalTriangle) {
  // A right-angle triangle on the XY plane with vertices (1,0,0), (0,1,0),
  // (0,0,0). The area is 0.5. The expected unnormalized normal's magnitude is 2
  // * Area = 1.0. The cross product of edges ((0,1,0)-(1,0,0)) x
  // ((0,0,0)-(1,0,0)) yields (0,0,1).
  const double vertices[] = {
      1.0, 0.0, 0.0,  // v0
      0.0, 1.0, 0.0,  // v1
      0.0, 0.0, 0.0,  // v2
  };
  const int indices[] = {0, 1, 2};  // Counter-clockwise order
  double normal_buffer[3] = {0.0, 0.0, 0.0};

  newellNormal<double, int>(vertices, indices, 3, normal_buffer);

  EXPECT_DOUBLE_EQ(normal_buffer[0], 0.0);
  EXPECT_DOUBLE_EQ(normal_buffer[1], 0.0);
  EXPECT_DOUBLE_EQ(normal_buffer[2], 1.0);
}

TEST(VMathTest, NewellNormalNonConvexArrowhead) {
  // A non-convex "arrowhead" shape on the XY plane.
  // The total area is 8.0 (sum of two triangles).
  // The expected unnormalized normal's magnitude is 2 * Area = 16.0.
  const double vertices[] = {
      0.0,  0.0, 0.0,  // v0: Origin
      2.0,  2.0, 0.0,  // v1: Top-right point
      0.0,  4.0, 0.0,  // v2: Top point
      -2.0, 2.0, 0.0,  // v3: Top-left point
  };
  const int indices[] = {0, 1, 2, 3};  // Counter-clockwise order
  double normal_buffer[3] = {0.0, 0.0, 0.0};

  newellNormal<double, int>(vertices, indices, 4, normal_buffer);

  EXPECT_DOUBLE_EQ(normal_buffer[0], 0.0);
  EXPECT_DOUBLE_EQ(normal_buffer[1], 0.0);
  EXPECT_DOUBLE_EQ(normal_buffer[2], 1.0);
}

TEST(VMathTest, NewellNormalNonConvexCShape) {
  // A non-convex 'C' shape.
  // This can be seen as a 3x3 square with a 2x1 rectangle removed.
  // Area = 3*3 - 2*1 = 7.0.
  // The expected unnormalized normal's magnitude is 2 * Area = 14.0.
  const double vertices[] = {
      0.0, 0.0, 0.0,  // v0
      3.0, 0.0, 0.0,  // v1
      3.0, 1.0, 0.0,  // v2
      1.0, 1.0, 0.0,  // v3 (indent)
      1.0, 2.0, 0.0,  // v4 (indent)
      3.0, 2.0, 0.0,  // v5
      3.0, 3.0, 0.0,  // v6
      0.0, 3.0, 0.0   // v7
  };
  const int indices[] = {0, 1, 2, 3, 4, 5, 6, 7};  // Counter-clockwise order
  double normal_buffer[3] = {0.0, 0.0, 0.0};

  newellNormal<double, int>(vertices, indices, 8, normal_buffer);

  EXPECT_DOUBLE_EQ(normal_buffer[0], 0.0);
  EXPECT_DOUBLE_EQ(normal_buffer[1], 0.0);
  EXPECT_DOUBLE_EQ(normal_buffer[2], 1.0);
}

}  // namespace vmath
}  // namespace vulpes
