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

#include <chrono>
#include <iostream>

#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

int main(int argc, char* argv[]) {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 3;
  using namespace std::chrono;
  //
  const auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0, 0., 0.}, {1., 2, 3}, {4, 5, 6});

  const index_t order = 2;

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);
  fe::FeExpressionCellConstant<Dim> bc([](const auto& fe_values, const auto&) {
    return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
  });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) { return 10.0 * (pt[0] * pt[1]); });
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = force * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, dof_handler, std::tuple(&wf_stiff, &wf_mass));
  assemble::WeakFormIntegratorQFree integrator_qfree(
      mesh, dof_handler, std::tuple(&wf_stiff, &wf_mass));

  const Eigen::Index ndof = fe_space.getBasis().size();
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    PROFILE(integrator_simplexify.integrate(cell_id));
    PROFILE(integrator_qfree.integrate(cell_id));
  }

  Profiler::start("A");
  Profiler::stop("A");
  Profiler::print();

  return 0;
}
