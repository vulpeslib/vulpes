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
  using real_t = double;
  using index_t = int64_t;
  constexpr std::size_t Dim = 2;
  constexpr std::size_t order = 1;
  //
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      "/workspaces/vulpes/wip/Mesh_P_20.vtk");
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> gamma(10.0);
  auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_IA = fe::inner(fe::n(u), fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = fe::inner(fe::n(u), fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = gamma * u * fe::neigh(v);

  std::cout << "Defined weak form" << std::endl;
  fe::FeValues<Dim> fe_values;

  std::cout << "Defined fe values" << std::endl;

  dofs::DofHandler dof_handler(mesh);
  // dof_handler.distributeDofs(fe_space);

  assemble::WeakFormIntegratorSimplexify integrator_simplexify(
      mesh, dof_handler, std::tuple(&gradugradv),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));
  // assemble::WeakFormIntegratorSimplexify integrator_simplexify_face_pt1(
  //     mesh, dof_handler, wf_IA);
  // assemble::WeakFormIntegratorSimplexify integrator_simplexify_face_pt2(
  //     mesh, dof_handler, wf_SA);
  // assemble::WeakFormIntegratorSimplexify integrator_simplexify_face_pt1n(
  //     mesh, dof_handler, wf_IAn);
  // assemble::WeakFormIntegratorSimplexify integrator_simplexify_face_pt2n(
  //     mesh, dof_handler, wf_SAn);
  // assemble::WeakFormIntegratorQFree integrator_qfree(mesh, dof_handler,
  //                                                    gradugradv);

  // ////////////////////////////////////////////////////////////////////////////
  // ////////////////////////////////////////////////////////////////////////////

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integrator_simplexify.integrate(cell_id);
    // integrator_simplexify_face_pt1.integrate(cell_id);
    // integrator_simplexify_face_pt2.integrate(cell_id);
    // integrator_simplexify_face_pt1n.integrate(cell_id);
    // integrator_simplexify_face_pt2n.integrate(cell_id);

    // output
    std::cout << "cell" << cell_id << std::endl;
    std::cout << integrator_simplexify.getIntegrals() << std::endl;
    // std::cout << "------------" << std::endl;
    // const auto& face_ints_IA =
    //     integrator_simplexify_face_pt1.getFaceIntegrals();
    // std::cout << face_ints_IA << std::endl;
    // std::cout << "------------" << std::endl;
    // const auto& face_ints_SA =
    //     integrator_simplexify_face_pt2.getFaceIntegrals();
    // std::cout << face_ints_SA << std::endl;
    // std::cout << "------------" << std::endl;
    // const auto& face_ints_IAn =
    //     integrator_simplexify_face_pt1n.getFaceIntegralsNeigh();
    // for (int i = 0; i < face_ints_IAn.dimension(2); ++i) {
    //   std::cout << face_ints_IAn.chip(i, 2) << std::endl;
    // }
    // std::cout << "------------" << std::endl;
    // const auto& face_ints_SAn =
    //     integrator_simplexify_face_pt2n.getFaceIntegralsNeigh();
    // for (int i = 0; i < face_ints_SAn.dimension(2); ++i) {
    //   std::cout << face_ints_SAn.chip(i, 2) << std::endl;
    // }
    // std::cout << "------------" << std::endl;
    std::cout << "------------" << std::endl;
  }

  // ////////////////////////////////////////////////////////////////////////////
  // ////////////////////////////////////////////////////////////////////////////

  // for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
  //   integrator_qfree.integrate(cell_id);
  //   std::cout << "cell" << cell_id << std::endl;
  //   std::cout << integrator_qfree.getIntegrals() << std::endl;
  // }

  // ////////////////////////////////////////////////////////////////////////////
  // ////////////////////////////////////////////////////////////////////////////
  // const auto n_dof_loc = fe_space.getBasis().size();
  // Eigen::MatrixXd cell_matrix = Eigen::MatrixXd::Zero(n_dof_loc, n_dof_loc);
  // // TODO: sukumar integration
  // {
  //   std::size_t order = gradugradv.computeOrder();
  //   const auto qrule_suk = qrule::QuadratureLibrary<2, double>::getRule(
  //       qrule::QuadratureElemType::TensorLegendre,
  //       std::max((order + 2) / 2, 1UL));
  //   auto qrule_suk_cpy = *qrule_suk;

  //   using PolynomialDouble =
  //       std::decay_t<decltype(fe_space.getBasis()[0].to<double>())>;
  //   std::vector<PolynomialDouble> fast_basis;
  //   for (const auto& p : fe_space.getBasis()) {
  //     fast_basis.push_back(p.to<double>());
  //   }

  //   cell_matrix.setZero();
  //   for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
  //     std::cout << "cell" << cell_id << std::endl;

  //     auto cell = geometry::Cell2D<double>{mesh, cell_id};

  //     Eigen::Vector<real_t, Dim> center =
  //         (cell.bbox.col(1) + cell.bbox.col(0)) * 0.5;
  //     Eigen::Vector<real_t, Dim> half_size =
  //         (cell.bbox.col(1) - cell.bbox.col(0)) * 0.5;
  //     cell.vtxs =
  //         (cell.vtxs.colwise() - center).array().colwise() /
  //         half_size.array();

  //     fe_values.evalAndApplyMapping(cell, fe::UpdateMapping);
  //     const auto n_vtxs = cell.vtxs.cols();
  //     for (int k = 0; k < n_vtxs; ++k) {
  //       const double x1 = cell.vtxs(0, k);
  //       const double y1 = cell.vtxs(1, k);
  //       const double x2 = cell.vtxs(0, (k + 1) % n_vtxs);
  //       const double y2 = cell.vtxs(1, (k + 1) % n_vtxs);

  //       const double y2y1 = y2 - y1;
  //       const double x1x2 = x1 - x2;
  //       const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
  //       const double bi = (y2y1 * x1 + x1x2 * y1) / dij;
  //       const double A = bi * dij;

  //       Profiler::start("sukumar");
  //       for (std::size_t q = 0; q < qrule_suk->nodes.size(); ++q) {
  //         const auto t = qrule_suk->nodes[q].point[0];
  //         const auto r = qrule_suk->nodes[q].point[1];
  //         const auto x = r * (x1 * (1 - t) + x2 * t);
  //         const auto y = r * (y1 * (1 - t) + y2 * t);
  //         qrule_suk_cpy.nodes[q].point[0] = x;
  //         qrule_suk_cpy.nodes[q].point[1] = y;
  //         fe_values.evalOnReferenceFrame(fast_basis, qrule_suk_cpy);
  //         fe_values.evalAndApplyMapping(
  //             cell, fe::UpdateGradients | fe::UpdateWeights);
  //         for (std::size_t i = 0; i < n_dof_loc; ++i) {
  //           for (std::size_t j = 0; j < n_dof_loc; ++j) {
  //             cell_matrix(i, j) += gradugradv.evaluate(fe_values, i, j, q) *
  //                                  fe_values.weights()[q] * r * A;
  //           }
  //         }
  //       }
  //       Profiler::stop("sukumar");
  //     }

  //     std::cout << cell_matrix << std::endl;
  //     cell_matrix.setZero();
  //   }
  // }

  // Profiler::print();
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
