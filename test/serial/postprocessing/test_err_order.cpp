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

#include <stdexcept>
#include <vector>

#include "vulpes/postprocessing/err_order.hpp"

namespace vulpes {
namespace postprocessing {

TEST(ComputeOrderTest, QuadraticConvergence) {
  const std::vector<double> h = {1.0, 0.5, 0.25};
  const double c = 3.0;
  std::vector<double> err;
  for (double hi : h) {
    err.push_back(c * hi * hi);
  }

  const auto orders = computeOrder(err, h);
  ASSERT_EQ(orders.size(), 2U);
  for (double order : orders) {
    EXPECT_NEAR(order, 2.0, 1e-10);
  }
}

TEST(ComputeOrderTest, SingleLevelReturnsEmpty) {
  const std::vector<double> err = {1e-3};
  const std::vector<double> h = {0.1};
  const auto orders = computeOrder(err, h);
  EXPECT_TRUE(orders.empty());
}

TEST(ComputeOrderTest, EmptyInputThrows) {
  const std::vector<double> err;
  const std::vector<double> h;
  EXPECT_THROW(computeOrder(err, h), std::invalid_argument);
}

TEST(ComputeOrderTest, MismatchedSizesThrows) {
  const std::vector<double> err = {1e-3, 1e-4};
  const std::vector<double> h = {0.1, 0.05, 0.025};
  EXPECT_THROW(computeOrder(err, h), std::invalid_argument);
}

}  // namespace postprocessing
}  // namespace vulpes
