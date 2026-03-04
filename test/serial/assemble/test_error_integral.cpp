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

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {

TEST(ErrorIntegralTest, ScalarExpressionIntegration2D) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;

  // Load mesh from test data
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      path + "mesh/mesh_periodic_p0_voronoi.vtu");

  // Setup FE space
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(1);

  // Setup dof handler and cell manager
  dofs::DofHandler dof_handler(mesh);
  assemble::CellManager cell_manager(mesh, fe_space);

  // Define exact solution: sin(2*pi*x)*sin(2*pi*y)
  auto u_exact_expr = fe::FeExpressionFunctionWrapper<Dim>(
      [](const auto& pt) {
        const double pi = M_PI;
        return std::sin(2.0 * pi * pt(0)) * std::sin(2.0 * pi * pt(1));
      },
      16);

  // Test 1: Integral of exact solution should be ~0
  double integral_u_exact = assemble::dg::integrateFeExpression<Dim>(
      mesh, cell_manager, u_exact_expr);
  EXPECT_NEAR(integral_u_exact, 0.0, 1e-10);

  // Test 2: Integral of u_exact^2 should be 0.25
  auto u_exact_squared = u_exact_expr * u_exact_expr;
  double integral_u_exact_squared = assemble::dg::integrateFeExpression<Dim>(
      mesh, cell_manager, u_exact_squared);
  EXPECT_NEAR(integral_u_exact_squared, 0.25, 1e-6);

  // Test 3: Integral of constant function should equal domain area
  fe::FeExpressionConstant<Dim> const_expr(1.0);
  double integral_const =
      assemble::dg::integrateFeExpression<Dim>(mesh, cell_manager, const_expr);
  double domain_area = 0.0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    domain_area += cell_ptr->measure();
  }
  EXPECT_NEAR(domain_area, 1.0, 1e-10);
  EXPECT_NEAR(integral_const, domain_area, 1e-10);
}

}  // namespace vulpes
