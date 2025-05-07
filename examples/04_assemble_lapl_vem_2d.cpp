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

#include <vulpes/assemble/integrator_vem.hpp>
#include <vulpes/dofs/dof_handler.hpp>
#include <vulpes/fe/fe_spaces/fe_vem.hpp>
#include <vulpes/geometry/mesher.hpp>

int main() {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  constexpr std::size_t order = 2;
  //
  const std::vector<Eigen::Vector<real_t, Dim>> vertices = {
      {0., 0.}, {3., 0.}, {3., 2.}, {1.5, 4.}, {0., 4.}};
  datastructure::CrsMapUncompressed<index_t> cell_vertices;
  cell_vertices.getRow(0) = {0, 1, 2, 3, 4};
  const geometry::Mesh2D<real_t, index_t> mesh(vertices, cell_vertices);

  fe::FeSpaceVEM<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));

  dofs::DofHandler dof_handler(mesh);
  // dof_handler.distributeDofs(fe_space);

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorVem integrator(
      mesh, cell_manager, std::tuple(&gradugradv));

  const Eigen::Index ndof = fe_space.getBasis().size();

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id);
    const auto& extra_mat = integrator.getExtraMatrices();
    const auto B = extra_mat[fe::FeSpaceVEM<Dim>::MatrixB];
    const auto D = extra_mat[fe::FeSpaceVEM<Dim>::MatrixD];
    std::cout << "MatrixB" << std::endl;
    std::cout << B << std::endl;
    std::cout << "MatrixD" << std::endl;
    std::cout << D << std::endl;
    const auto& I = integrator.getIntegrals();
    Eigen::Map<const Eigen::MatrixXd> almost_G(&I(0, 0, 0), ndof, ndof);
    std::cout << "MatrixG" << std::endl;
    Eigen::MatrixXd G = almost_G;
    G.col(0).array() = 0.0;
    G.row(0) = extra_mat[fe::FeSpaceVEM<Dim>::MomentProjection];
    std::cout << G << std::endl;
    std::cout << "BD" << std::endl;
    std::cout << B * D << std::endl;
    std::cout << "err" << std::endl;
    std::cout << (G - B * D).cwiseAbs().maxCoeff() << std::endl;
    std::cout << "====================" << std::endl;
  }
  return 0;
}
