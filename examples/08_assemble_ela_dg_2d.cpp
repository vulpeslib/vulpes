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
#include "vulpes/utils/expression_parser.hpp"

namespace internal {
// in Matlab monomials are ordered in tensor order
// instead we order them by exponent sum
// here we compute the permutation matrix of this correspondence
Eigen::PermutationMatrix<-1, -1> computePermutationMatrix(int32_t order) {
  const auto ndof = (order + 1) * (order + 2) / 2;
  std::size_t idx = 0;
  Eigen::VectorXi p(ndof);
  for (int i = 0; i < order + 1; ++i) {
    for (int j = 0; j < order + 1; ++j) {
      if (i + j > order) {
        continue;
      }
      p(idx++) = vulpes::monomial::getLinearIndex<2, int32_t>({i, j});
    }
  }
  Eigen::PermutationMatrix<-1, -1> P;
  P.indices() = p;
  return P;
}
}  // namespace internal

int main() {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  ExpressionParser<Dim> expr("sin(x)*y", {"x", "y"});
  const std::string path = "/workspaces/vulpes/test/data/";
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "Mesh_P_20.vtk");

  const index_t order = 1;
  const auto P = internal::computePermutationMatrix(order);

  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  fe::FeExpressionConstant<Dim> lambda(1.0);
  fe::FeExpressionConstant<Dim> twice_mu(1.0);
  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff));
  assemble::WeakFormIntegratorQFree integrator_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff));
  const Eigen::Index ndof = fe_space.getBasis().size() * Dim;

  std::cout << std::scientific << std::setprecision(17);

  Profiler::start("integration");
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    integrator_qfree.integrate(cell_id);

    const auto& I = integrator_simplexify.getIntegrals();
    const auto& Iq = integrator_qfree.getIntegrals();

    {
      Eigen::Map<const Eigen::MatrixXd> Aloc(&I(0, 0, 0), ndof, ndof);
      std::cout << Aloc << std::endl;
    }
    {
      Eigen::Map<const Eigen::MatrixXd> Aloc(&Iq(0, 0, 0), ndof, ndof);
      std::cout << Aloc << std::endl;
    }
    std::cout << "------" << std::endl;
  }
  Profiler::stop("integration");
  Profiler::print();

  return 0;
}
