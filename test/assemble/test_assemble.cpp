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

#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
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
  constexpr std::size_t order = 2;
  //
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      "/workspaces/vulpes/wip/Mesh_C_20.vtk");
  mesh.outputVTU("tmp.vtu");
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  auto gradugradv = fe::inner(fe::grad(u), fe::grad(v));

  std::cout << "Defined weak form" << std::endl;
  fe::FeValues<Dim> fe_values;

  std::cout << "Defined fe values" << std::endl;

  dofs::DofHandler dof_handler(mesh);
  // dof_handler.distributeDofs(fe_space);
  // assemble::WeakFormIntegratorGauss integrator(mesh, dof_handler,
  // gradugradv);

  const auto n_dof_loc = fe_space.getBasis().size();
  Eigen::MatrixXd cell_matrix = Eigen::MatrixXd::Zero(n_dof_loc, n_dof_loc);

  {
    const auto qrule_gauss = qrule::QuadratureLibrary<2, mpf_class>::getRule(
        qrule::QuadratureElemType::TensorLegendre, 16);
    auto qrule11 = *qrule_gauss;
    for (auto& pt : qrule11.nodes) {
      pt.weight *= (1 << Dim);
      for (std::size_t d = 0; d < Dim; ++d) {
        pt.point[d] = pt.point[d] * 2.0 - 1.0;
      }
    }
    const auto n_q_nodes = qrule_gauss->nodes.size();
    fe_values.evalOnReferenceFrame(fe_space.getBasis(), qrule11);

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      std::cout << "cell" << cell_id << std::endl;

      // integrator.integrate(cell_id, gradugradv);
      const auto cell = geometry::Cell2D<double>{mesh, cell_id};
      fe_values.evalAndApplyMapping(cell, fe::UpdateAll);

      for (std::size_t q = 0; q < n_q_nodes; ++q) {
        for (std::size_t i = 0; i < n_dof_loc; ++i) {
          for (std::size_t j = 0; j < n_dof_loc; ++j) {
            cell_matrix(i, j) += gradugradv.evaluate(fe_values, i, j, q) *
                                 fe_values.weights()[q];
          }
        }
      }

      std::cout << cell_matrix << std::endl;
      cell_matrix.setZero();
    }
  }

  ////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////

  {
    const auto qrule_simplex = qrule::QuadratureLibrary<2, mpf_class>::getRule(
        qrule::QuadratureElemType::Simplex, gradugradv.computeOrder() + 1);
    auto qrule_simplex_d = qrule::castRule<double>(*qrule_simplex);
    auto qrule_copy = qrule::castRule<double>(*qrule_simplex);

    using PolynomialDouble =
        std::decay_t<decltype(fe_space.getBasis()[0].to<double>())>;
    std::vector<PolynomialDouble> fast_basis;
    for (const auto& p : fe_space.getBasis()) {
      fast_basis.push_back(p.to<double>());
    }

    const std::size_t n_q_nodes_simplex = qrule_copy.nodes.size();

    cell_matrix.setZero();
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      std::cout << "cell" << cell_id << std::endl;

      auto cell = geometry::Cell2D<double>{mesh, cell_id};

      Eigen::Vector<real_t, Dim> center =
          (cell.bbox.col(1) + cell.bbox.col(0)) * 0.5;
      Eigen::Vector<real_t, Dim> half_size =
          (cell.bbox.col(1) - cell.bbox.col(0)) * 0.5;
      cell.vtxs =
          (cell.vtxs.colwise() - center).array().colwise() / half_size.array();

      // compute and store bbox transformation
      fe_values.evalAndApplyMapping(cell, fe::UpdateAll);

      geometry::Simplexify<2> triangulation(cell);
      const auto& triangles = triangulation.getSimplexesList();
      const auto& points = triangulation.getPointList();
      for (int k = 0; k < triangulation.getNumSimplexes(); ++k) {
        const Eigen::Vector<double, Dim> p1 = points.col(triangles.coeff(0, k));
        Eigen::Matrix<double, Dim, Dim> P;
        for (std::size_t d = 0; d < Dim; ++d) {
          P.col(d) = points.col(triangles.coeff(d + 1, k)) - p1;
        }
        const double jacDet = std::abs(vmath::determinant(P));
        for (std::size_t q = 0; q < n_q_nodes_simplex; ++q) {
          qrule_copy.nodes[q].weight = qrule_simplex_d.nodes[q].weight * jacDet;
          Eigen::Map<Eigen::Vector<double, 2>> pt_map_src(
              qrule_simplex_d.nodes[q].point.data());
          Eigen::Map<Eigen::Vector<double, 2>> pt_map_dst(
              qrule_copy.nodes[q].point.data());
          pt_map_dst = P * pt_map_src + p1;

          std::cout << "qpt:" << pt_map_dst.transpose() << std::endl;
        }
        std::cout << "jacDet" << jacDet << std::endl;
        std::cout << P << std::endl;
        fe_values.evalOnReferenceFrame(fast_basis, qrule_copy);
        fe_values.evalAndApplyMapping(cell,
                                      fe::UpdateGradients | fe::UpdateWeights);
        for (std::size_t q = 0; q < n_q_nodes_simplex; ++q) {
          for (std::size_t i = 0; i < n_dof_loc; ++i) {
            for (std::size_t j = 0; j < n_dof_loc; ++j) {
              // WARNING: here should not update weights
              cell_matrix(i, j) += gradugradv.evaluate(fe_values, i, j, q) *
                                   fe_values.weights()[q];
            }
          }
        }
      }

      std::cout << cell_matrix << std::endl;
      cell_matrix.setZero();
    }
  }

  ////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////

  {
    using PolyType =
        std::decay_t<decltype(fe_space.getBasis()[0].template to<double>())>;
    Eigen::Matrix<PolyType, -1, -1> poly_table(n_dof_loc, n_dof_loc);
    for (std::size_t i = 0; i < n_dof_loc; ++i) {
      for (std::size_t j = 0; j < n_dof_loc; ++j) {
        poly_table(i, j) = gradugradv.evaluatePoly(i, j).template to<double>();
        std::cout << poly_table(i, j) << std::endl;
      }
    }

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      std::cout << "cell" << cell_id << std::endl;

      // integrator.integrate(cell_id, gradugradv);
      auto cell = geometry::Cell2D<double>{mesh, cell_id};

      Eigen::Vector<real_t, Dim> center =
          (cell.bbox.col(1) + cell.bbox.col(0)) * 0.5;
      Eigen::Vector<real_t, Dim> half_size =
          (cell.bbox.col(1) - cell.bbox.col(0)) * 0.5;
      cell.vtxs =
          (cell.vtxs.colwise() - center).array().colwise() / half_size.array();

      const auto [aints, eints] =
          qfree::integrateMonomialsQuadratureFree2D<true>(
              cell, gradugradv.computeOrder() + 1);
      const datastructure::SimplexDataView<2, true, double, std::size_t>
          aints_view(aints.begin(), aints.dim());
      for (std::size_t i = 0; i < n_dof_loc; ++i) {
        for (std::size_t j = 0; j < n_dof_loc; ++j) {
          cell_matrix(i, j) += poly_table(i, j).integrate(aints_view);
        }
      }

      std::cout << cell_matrix << std::endl;
      cell_matrix.setZero();
    }
  }

  ////////////////////////////////////////////////////////////////////////////
  ////////////////////////////////////////////////////////////////////////////

  // TODO: sukumar integration
  {
    const auto qrule_suk = qrule::QuadratureLibrary<2, double>::getRule(
        qrule::QuadratureElemType::TensorLegendre, 8);
    auto qrule_suk_cpy = *qrule_suk;

    using PolynomialDouble =
        std::decay_t<decltype(fe_space.getBasis()[0].to<double>())>;
    std::vector<PolynomialDouble> fast_basis;
    for (const auto& p : fe_space.getBasis()) {
      fast_basis.push_back(p.to<double>());
    }

    cell_matrix.setZero();
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      std::cout << "cell" << cell_id << std::endl;

      auto cell = geometry::Cell2D<double>{mesh, cell_id};
      Eigen::Vector<real_t, Dim> center =
          (cell.bbox.col(1) + cell.bbox.col(0)) * 0.5;
      Eigen::Vector<real_t, Dim> half_size =
          (cell.bbox.col(1) - cell.bbox.col(0)) * 0.5;
      cell.vtxs =
          (cell.vtxs.colwise() - center).array().colwise() / half_size.array();

      const auto n_vtxs = cell.vtxs.cols();
      for (int k = 0; k < n_vtxs; ++k) {
        const double x1 = cell.vtxs(0, k);
        const double y1 = cell.vtxs(1, k);
        const double x2 = cell.vtxs(0, (k + 1) % n_vtxs);
        const double y2 = cell.vtxs(1, (k + 1) % n_vtxs);

        const double y2y1 = y2 - y1;
        const double x1x2 = x1 - x2;
        const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
        const double bi = (y2y1 * x1 + x1x2 * y1) / dij;
        const double A = bi * dij;

        for (std::size_t q = 0; q < qrule_suk->nodes.size(); ++q) {
          const auto t = qrule_suk->nodes[q].point[0];
          const auto r = qrule_suk->nodes[q].point[1];
          const auto x = r * (x1 * (1 - t) + x2 * t);
          const auto y = r * (y1 * (1 - t) + y2 * t);
          qrule_suk_cpy.nodes[q].point[0] = x;
          qrule_suk_cpy.nodes[q].point[1] = y;
          // TODO: compute transformation
          fe_values.evalOnReferenceFrame(fast_basis, qrule_suk_cpy);
          fe_values.evalAndApplyMapping(cell, fe::UpdateGradients | fe::UpdateWeights);
          for (std::size_t i = 0; i < n_dof_loc; ++i) {
            for (std::size_t j = 0; j < n_dof_loc; ++j) {
              cell_matrix(i, j) += gradugradv.evaluate(fe_values, i, j, q) *
                                   fe_values.weights()[q] * r * A;
            }
          }
        }
      }

      std::cout << cell_matrix << std::endl;
      cell_matrix.setZero();
    }
  }
}

// qfree, simplexify, smart(gaussian if possible)
// different shapes

}  // namespace vulpes