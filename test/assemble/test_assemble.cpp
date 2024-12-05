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

#include "vulpes/assemble/integrator.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/quadrature/simplex.hpp"

namespace vulpes {

// test for several fe spaces on one element mesh of
// triangles and squares (2d and 3d)
// if triangulation and quadrature is fine we suppose we
// should be fine also for polyhedral elements (at the start)
TEST(AssembleTest, Test1) {
  using real_t = double;
  using index_t = int64_t;
  constexpr std::size_t Dim = 2;
  constexpr std::size_t order = 4;
  //
  const auto mesh =
      geometry::mesh2d::rectangle<real_t, index_t>({0., 0.}, {1., 1.}, {1, 1});
  fe::FeSpaceLagrangeCP<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  using namespace fe;
  auto gradugradv = inner(grad(u), grad(v));

  fe::FeValues<Dim> fe_values;
  const auto qrule_mpf = qrule::getTriangleTabledQuadrature(order);
  fe_values.evalOnReferenceFrame(fe_space, qrule_mpf);

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::WeakFormIntegratorSimplexify integrator(mesh, dof_handler);

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id, gradugradv);
    const auto cell = geometry::Cell2D<double>{};
    fe_values.reinit(cell, gradugradv.computeUpdateFlags());
  }
}

}  // namespace vulpes