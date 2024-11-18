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

#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace qrule {

TEST(QRuleTest, QuadratureLibrary) {
  const auto rule1 =
      QuadratureLibrary<1>::getRule(QuadtratureElemType::TensorLegendre, 1);
  const auto rule2 =
      QuadratureLibrary<1>::getRule(QuadtratureElemType::TensorLobatto, 1);
  const auto rule3 =
      QuadratureLibrary<2>::getRule(QuadtratureElemType::TensorLegendre, 2);
  const auto rule4 =
      QuadratureLibrary<2>::getRule(QuadtratureElemType::Simplex, 2);
  const auto rule5 =
      QuadratureLibrary<3>::getRule(QuadtratureElemType::TensorLegendre, 2);
  const auto rule6 =
      QuadratureLibrary<3>::getRule(QuadtratureElemType::Simplex, 2);
}

}  // namespace qrule
}  // namespace vulpes
