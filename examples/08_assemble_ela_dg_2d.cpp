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

int main() {
  using namespace vulpes;
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;
  //
  const std::string path = "/workspaces/vulpes/test/data/";
  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");

  // const auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
  //     {0, 0, 0}, {1, 1, 1}, {15, 15, 15});
  std::cout << std::scientific << std::setprecision(17);

  const index_t order = 1;
  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim>;
  FeSpace fe_space(order);
  fe::TrialFunction<FeSpace, 0, Dim> u(fe_space);
  fe::TestFunction<FeSpace, 0, Dim> v(fe_space);
  fe::TrialFunction<FeSpace> u_comp(fe_space);
  fe::TestFunction<FeSpace> v_comp(fe_space);
  fe::FeExpressionConstant<Dim> lambda(1.0);
  fe::FeExpressionConstant<Dim> twice_mu(1.0);
  fe::FeExpressionConstant<Dim> lambda_plus_twice_mu(2.0);
  auto wf_stiff = twice_mu * fe::inner(fe::symgrad(u), fe::symgrad(v)) +
                  lambda * (fe::trsymgrad(u) * fe::trsymgrad(v));

  auto n = fe::normal(fe_space);
  auto wf_IT = twice_mu * fe::inner(fe::symgrad(u), fe::outer(v, n)) +
               lambda * (fe::trsymgrad(u) * fe::inner(v, n));
  auto wf_S = lambda_plus_twice_mu * fe::inner(u, v);
  auto wf_ITn =
      twice_mu * fe::inner(fe::symgrad(u), fe::outer(fe::neigh(v), n)) +
      lambda * (fe::trsymgrad(u) * fe::inner(fe::neigh(v), n));

  // `ondiag` is not strictly needed, it just makes simplixification integrals
  // faster by signaling to compute only the diagonal blocks of the matrix
  // It has no effect if you employ qfree integration
  auto wf_mass = fe::ondiag<Dim>(fe::inner(u, v));
  auto wf_Sn = lambda_plus_twice_mu * fe::inner(u, fe::neigh(v));
  auto wf_mass_comp = u_comp * v_comp;
  auto wf_stiff_comp = fe::inner(u_comp, v_comp);

  auto wf_IA = fe::inner(n, fe::grad(u_comp)) * v_comp;

  const Eigen::Index ndof = fe_space.getBasis().size() * Dim;
  const Eigen::Index ndof_comp = fe_space.getBasis().size();

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_simplexify(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IT, &wf_S, &wf_ITn, &wf_Sn));
  assemble::WeakFormIntegratorQFree int_qfree_sca(
      mesh, cell_manager, std::tuple(&wf_stiff_comp, &wf_mass_comp),
      std::tuple(&wf_IA));

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    PROFILE(int_simplexify.integrate(cell_id));
    PROFILE(int_qfree.integrate(cell_id));

    const auto cell_id_str = std::to_string(cell_id);

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_stiff);
      const auto Alocq = int_qfree.getIntegral(&wf_stiff);
      const double err1 = (Alocq - Aloc).cwiseAbs().maxCoeff();
      const auto Aloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/A_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Aloc_ref - Aloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-14);
      assert(err2 < 1e-14);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_mass);
      const auto Mlocq = int_qfree.getIntegral(&wf_mass);
      const double err1 = (Mlocq - Mloc).cwiseAbs().maxCoeff();
      const auto Mloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/M_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Mloc_ref - Mloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-14);
      assert(err2 < 1e-14);
    }

    /////////////////////////////////////////////////////////////////////////

    {
      const auto Aloc = int_simplexify.getIntegral(&wf_IT);
      const auto Alocq = int_qfree.getIntegral(&wf_IT);
      const double err1 = (Alocq - Aloc).cwiseAbs().maxCoeff();
      const auto Aloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/IT_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Aloc_ref - Aloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-14);
      assert(err2 < 1e-14);
    }

    {
      const auto Mloc = int_simplexify.getIntegral(&wf_S);
      const auto Mlocq = int_qfree.getIntegral(&wf_S);
      const double err1 = (Mloc - Mlocq).cwiseAbs().maxCoeff();
      const auto Mloc_ref = io::readCSVToEigenMatrix(
          path + "elasticity/S_loc_ela_" + cell_id_str + ".txt");
      const double err2 = (Mloc_ref - Mloc).cwiseAbs().maxCoeff();
      assert(err1 < 1e-14);
      assert(err2 < 1e-14);
    }

    /////////////////////////////////////////////////////////////////////////

    const auto ITn_ref_all = io::readCSVToEigenMatrix(
        path + "elasticity/ITn_loc_ela_" + cell_id_str + ".txt");
    const auto Sn_ref_all = io::readCSVToEigenMatrix(
        path + "elasticity/Sn_loc_ela_" + cell_id_str + ".txt");
    for (index_t ni = 0; ni < mesh.getDualMap()[cell_id].size(); ++ni) {
      std::cout << "------------" << std::endl;
      {
        const auto ITn = int_simplexify.getIntegral(&wf_ITn, ni);
        const auto ITnq = int_qfree.getIntegral(&wf_ITn, ni);
        Eigen::Map<const Eigen::MatrixXd> ITn_ref{
            ITn_ref_all.data() + ndof * ndof * ni, ndof, ndof};
        const double err1 = (ITn - ITnq).cwiseAbs().maxCoeff();
        assert(err1 < 1e-14);
        const double err2 = (ITn - ITn_ref).cwiseAbs().maxCoeff();
        assert(err2 < 1e-14);
      }
      std::cout << "---" << std::endl;
      {
        const auto Sn = int_simplexify.getIntegral(&wf_Sn, ni);
        const auto Snq = int_qfree.getIntegral(&wf_Sn, ni);
        Eigen::Map<const Eigen::MatrixXd> Sn_ref{
            Sn_ref_all.data() + ndof * ndof * ni, ndof, ndof};
        const double err1 = (Sn - Snq).cwiseAbs().maxCoeff();
        assert(err1 < 1e-14);
        const double err2 = (Sn - Sn_ref).cwiseAbs().maxCoeff();
        assert(err2 < 1e-14);
      }
    }
    std::cout << "===================" << std::endl;
    std::cout << "===================" << std::endl;
  }

  return 0;
}
