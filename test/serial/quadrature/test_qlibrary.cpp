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

#include <gtest/gtest.h>

#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace qrule {

TEST(QRuleTest, QuadratureLibraryDouble) {
  const auto rule1 = QuadratureLibrary<1, double>::getRule(
      QuadratureElemType::TensorLegendre, 2);
  const auto rule2 = QuadratureLibrary<1, double>::getRule(
      QuadratureElemType::TensorLobatto, 2);
  const auto rule3 = QuadratureLibrary<2, double>::getRule(
      QuadratureElemType::TensorLegendre, 2);
  const auto rule4 =
      QuadratureLibrary<2, double>::getRule(QuadratureElemType::Simplex, 2);
  const auto rule5 = QuadratureLibrary<3, double>::getRule(
      QuadratureElemType::TensorLegendre, 2);
  const auto rule6 =
      QuadratureLibrary<3, double>::getRule(QuadratureElemType::Simplex, 2);
}

TEST(QRuleTest, QuadratureLibraryGMP) {
  const auto rule1 = QuadratureLibrary<1, mpf_class>::getRule(
      QuadratureElemType::TensorLegendre, 2);
  const auto rule2 = QuadratureLibrary<1, mpf_class>::getRule(
      QuadratureElemType::TensorLobatto, 2);
  const auto rule3 = QuadratureLibrary<2, mpf_class>::getRule(
      QuadratureElemType::TensorLegendre, 2);
  const auto rule4 =
      QuadratureLibrary<2, mpf_class>::getRule(QuadratureElemType::Simplex, 2);
  const auto rule5 = QuadratureLibrary<3, mpf_class>::getRule(
      QuadratureElemType::TensorLegendre, 2);
  const auto rule6 =
      QuadratureLibrary<3, mpf_class>::getRule(QuadratureElemType::Simplex, 2);
}

}  // namespace qrule
}  // namespace vulpes
