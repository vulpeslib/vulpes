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

#include <iostream>

// #include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {

// test for several fe spaces on one element mesh of
// triangles and squares (2d and 3d)
// if triangulation and quadrature is fine we suppose we
// should be fine also for polyhedral elements (at the start)
TEST(AssembleTest, Test2D_DG) {
  // using real_t = double;
  // using index_t = int64_t;
  // constexpr std::size_t Dim = 2;
  // constexpr std::size_t order = 1;
  // //
  // const auto mesh = geometry::mesh2d::read<real_t, index_t>(
  //     "/workspaces/vulpes/wip/Mesh_P_20.vtk");
  // fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  // fe::TrialFunction u(fe_space);
  // fe::TestFunction v(fe_space);
  // fe::FeExpressionConstant<Dim> gamma(10.0);
  // auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));
  // auto wf_IA = fe::inner(fe::n(u), fe::grad(u)) * v;
  // auto wf_SA = gamma * u * v;
  // auto wf_IAn = fe::inner(fe::n(u), fe::grad(u)) * fe::neigh(v);
  // auto wf_SAn = gamma * u * fe::neigh(v);

  // std::cout << "Defined weak form" << std::endl;
  // fe::FeValues<Dim> fe_values;

  // std::cout << "Defined fe values" << std::endl;

  // dofs::DofHandler dof_handler(mesh);
  // // dof_handler.distributeDofs(fe_space);

  // assemble::WeakFormIntegratorSimplexify integrator_simplexify(
  //     mesh, dof_handler, std::tuple(&gradugradv),
  //     std::tuple(&wf_SA, &wf_IA, &wf_IAn, &wf_SAn));

  // //
  // ////////////////////////////////////////////////////////////////////////////
  // //
  // ////////////////////////////////////////////////////////////////////////////

  // for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
  //   integrator_simplexify.integrate(cell_id);

  //   // output
  //   std::cout << "cell" << cell_id << std::endl;
  //   std::cout << integrator_simplexify.getIntegrals() << std::endl;
  //   std::cout << "------------" << std::endl;
  // }
}

// qfree, simplexify, smart(gaussian if possible)
// different shapes

TEST(AssembleTest, Test2D_CGP) {
  using real_t = double;
  using index_t = std::size_t;
  constexpr std::size_t Dim = 2;
  constexpr std::size_t order = 1;
  //
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0, 0.}, {2., 3}, {10, 15}, true);

  fe::FeSpaceLagrangeCP<Dim> fe_space(order);
  // fe::TrialFunction u(fe_space);
  // fe::TestFunction v(fe_space);
  // auto expr = fe::inner(fe::grad(u), fe::grad(v));

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // assemble::WeakFormIntegratorGauss integrator(mesh, dof_handler, expr);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // integrator.integrate(cell_id);
    // get integral and put it in matrix
  }

  // put dirichlet bc

  // solve system

  // check error
}

}  // namespace vulpes
