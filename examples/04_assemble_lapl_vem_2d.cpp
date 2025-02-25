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

#include <vector>
#include <vulpes/geometry/mesher.hpp>
#include <vulpes/fe/fe_spaces/fe_scaled_monomials.hpp>
#include <vulpes/assemble/integrator_vem.hpp>

namespace vulpes {
int main() {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  constexpr std::size_t order = 1;
  //
  const auto mesh = geometry::mesh2d::read<real_t, index_t>("");
  fe::FeSpaceVEM<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));

  dofs::DofHandler dof_handler(mesh);
  // dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorVem integrator_simplexify(
      mesh, dof_handler, std::tuple(&gradugradv));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
  }
  return 0;
}
}  // namespace vulpes
