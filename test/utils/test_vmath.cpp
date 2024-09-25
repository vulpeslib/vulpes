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

#include <gmp.h>
#include <gmpxx.h>
#include <gtest/gtest.h>

#include <cstddef>
#include <limits>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace vmath {
// TEST(VMathTest, PowTest) {
//   EXPECT_EQ(ipow(0, 0), 1);
//   EXPECT_EQ(upow(0, 0U), 1);
//   EXPECT_EQ(upow(2, 11U), 2048UL);
//   EXPECT_EQ(ipow(2.0, -1), 0.5);
//   EXPECT_EQ(ipow(2.0, -2), 0.25);
// }

// TEST(VMathTest, AbsTest) {
//   EXPECT_EQ(abs(1), 1);
//   EXPECT_EQ(abs(-1), 1);
//   EXPECT_EQ(abs<mpf_class>(mpf_class(-1)), mpf_class(1));
//   EXPECT_EQ(abs<mpf_class>(mpq_class(-1)), mpq_class(1));
// }

// TEST(VMathTest, PiTest) {
//   EXPECT_EQ(pi<float>(), 3.141592653F);
//   EXPECT_EQ(pi<double>(), 3.14159265358979323);
//   mpf_set_default_prec(256);
//   EXPECT_EQ(
//       pi<mpf_class>(),
//       mpf_class(
//           "3."
//           "14159265358979323846264338327950288419716939937510582097494459230781"
//           "64062862089986280348253421170679821480865132823066470938446095505822"
//       )
//   );
// }

// TEST(VMathTest, EpsTest) {
//   EXPECT_EQ(epsilon<double>(), std::numeric_limits<double>::epsilon());
//   EXPECT_EQ(epsilon<float>(), std::numeric_limits<float>::epsilon());
//   mpf_set_default_prec(256);
//   EXPECT_TRUE(
//       abs(epsilon<mpf_class>() - mpf_class("1e-64")) <  // NOLINT
//       mpf_class("1e-128")
//   );
// }

// TEST(VMathTest, PrecisionTest) {
//   EXPECT_EQ(precision(0.0), 64UL);
//   EXPECT_EQ(precision(0.0F), 32UL);
//   mpf_set_default_prec(256);
//   EXPECT_EQ(precision(mpf_class(0)), 256UL);
// }

// TEST(VMathTest, CastTest) {
//   const float float_x = to<double, float>(1.0);
//   EXPECT_EQ(float_x, 1.0F);
//   const std::size_t sizet_x = to<double, std::size_t>(1.9);
//   EXPECT_EQ(sizet_x, 1UL);
//   const mpf_class mpf_x = to<double, mpf_class>(1.0);
//   EXPECT_EQ(mpf_x, mpf_class(1.0));
//   const double double_x = to<mpf_class, double>(mpf_class(1.0));
//   EXPECT_EQ(double_x, 1.0);
// }
}  // namespace vmath
}  // namespace vulpes
