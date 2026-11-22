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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gtest/gtest.h>

#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace qrule {

TEST(QRuleTest, DefaultDegree) {
  const QuadratureRule<double, 1> rule;
  EXPECT_EQ(rule.degree, 0U);
}

TEST(QRuleTest, CastRule) {
  const QuadratureRule<double, 1> src_rule = {
      .nodes = {{{1.}, 2.}, {{3.}, 4.}, {{5.}, 6.}}, .degree = 3ULL};
  const auto dst_rule = castRule<float>(src_rule);

  EXPECT_EQ(dst_rule.degree, src_rule.degree);
  EXPECT_EQ(dst_rule.nodes.size(), src_rule.nodes.size());
  EXPECT_EQ(dst_rule.nodes[0].weight, src_rule.nodes[0].weight);
  EXPECT_EQ(dst_rule.nodes[1].weight, src_rule.nodes[1].weight);
  EXPECT_EQ(dst_rule.nodes[2].weight, src_rule.nodes[2].weight);
  EXPECT_EQ(dst_rule.nodes[0].point[0], src_rule.nodes[0].point[0]);
  EXPECT_EQ(dst_rule.nodes[1].point[0], src_rule.nodes[1].point[0]);
  EXPECT_EQ(dst_rule.nodes[2].point[0], src_rule.nodes[2].point[0]);
}

}  // namespace qrule
}  // namespace vulpes
