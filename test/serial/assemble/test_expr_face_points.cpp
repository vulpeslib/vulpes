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

// FeExpressionFacePointsNeedNeigh: a face leaf filled per quadrature point
// from both sides of the face.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <tuple>
#include <vector>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace {

using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;
using FeSpace = fe::FeSpaceModalLegendreDQ<dim>;

// Checks, on every cell of a mesh with unit periods (or none), that
//  - the neighbour's quadrature points are the own points (up to a period),
//  - own and neighbour traces of a DG field, filled per point, integrate like
//    the bilinear forms U * V and neigh(U) * V applied to that field,
//  - a per-face constant filled at every point reproduces the per-face
//    constant leaf.
template <typename MeshType>
void checkFacePoints(const MeshType& mesh, std::size_t order) {
  const FeSpace fe_space(order);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();
  assemble::CellManager cell_manager(mesh, fe_space);
  const auto& c2d = dof_handler.getCellToDof();

  // A discontinuous DG field, indexed by dof.
  Eigen::VectorXd w(static_cast<Eigen::Index>(dof_handler.ndofs()));
  for (Eigen::Index i = 0; i < w.size(); ++i) {
    w[i] = std::sin(1.7 * static_cast<double>(i) + 0.3);
  }
  const auto trace = [&w, &c2d](const fe::FeValues<dim>& fv, std::size_t q) {
    const auto dofs = c2d[fv.getCellId()];
    double val = 0.0;
    for (Eigen::Index k = 0; k < fv.getShapeEval().rows(); ++k) {
      val += w[dofs[k]] * fv.getShapeEval()(k, q);
    }
    return val;
  };
  const auto face_value = [](const fe::FeValues<dim>& fv) {
    return 1.0 + fv.getCellId() + 0.1 * fv.getFaceId();
  };

  using Points = fe::FeExpressionFacePointsNeedNeigh<dim>;
  using CellsT = fe::CellsType<dim>;
  const Points own(
      [&trace](
          const fe::FeValues<dim>& fv, const CellsT&,
          std::vector<double>& vals) {
        for (std::size_t q = 0; q < vals.size(); ++q) {
          vals[q] = trace(fv, q);
        }
      },
      order);
  const Points neigh(
      [&trace](
          const fe::FeValues<dim>& fv, const CellsT&,
          std::vector<double>& vals) {
        for (std::size_t q = 0; q < vals.size(); ++q) {
          vals[q] = trace(fv.neighValues(), q);
        }
      },
      order);
  const Points constant(
      [&face_value](
          const fe::FeValues<dim>& fv, const CellsT&,
          std::vector<double>& vals) {
        std::fill(vals.begin(), vals.end(), face_value(fv));
      },
      0);
  double max_point_gap = 0.0;
  const fe::FeExpressionFacePointsNeedNeigh<
      dim, fe::UpdateValues | fe::UpdateQuadraturePts>
      gap(
          [&max_point_gap](
              const fe::FeValues<dim>& fv, const CellsT&,
              std::vector<double>& vals) {
            for (std::size_t q = 0; q < vals.size(); ++q) {
              Eigen::Vector<double, dim> d =
                  fv.qpts().col(q) - fv.neighValues().qpts().col(q);
              d = (d.array() - d.array().round()).matrix();
              max_point_gap = std::max(max_point_gap, d.norm());
              vals[q] = 0.0;
            }
          },
          0);

  const fe::FeExpressionCellConstantNeedNeigh<dim, fe::UpdateNeighborValues>
      one([](const fe::FeValues<dim>&, const CellsT&) { return 1.0; });
  const fe::FeExpressionCellConstantNeedNeigh<dim, fe::UpdateNeighborValues>
      constant_ref([&face_value](const fe::FeValues<dim>& fv, const CellsT&) {
        return face_value(fv);
      });

  const fe::TrialFunction<FeSpace> U(fe_space);
  const fe::TestFunction<FeSpace> V(fe_space);
  auto wf_own = own * V;
  auto wf_neigh = neigh * V;
  auto wf_constant = constant * V;
  auto wf_gap = gap * V;
  auto wf_own_ref = one * U * V;
  auto wf_neigh_ref = fe::neigh(U) * V;
  auto wf_constant_ref = constant_ref * V;
  // The integrator needs a volume form.
  auto wf_mass = U * V;
  assemble::WeakFormIntegratorSimplexify integ(
      mesh, cell_manager, std::tuple(&wf_mass),
      std::tuple(
          &wf_own, &wf_neigh, &wf_constant, &wf_gap, &wf_own_ref, &wf_neigh_ref,
          &wf_constant_ref));

  constexpr double tol = 1e-13;
  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    integ.integrate(cell_id);
    const auto dofs = c2d[cell_id];
    Eigen::VectorXd w_own(dofs.size());
    for (Eigen::Index k = 0; k < w_own.size(); ++k) {
      w_own[k] = w[dofs[k]];
    }
    const Eigen::VectorXd own_ref = integ.getIntegral(&wf_own_ref) * w_own;
    EXPECT_LT((integ.getIntegral(&wf_own) - own_ref).norm(), tol)
        << "cell " << cell_id;

    Eigen::VectorXd neigh_ref = Eigen::VectorXd::Zero(dofs.size());
    const auto& neighs = mesh.getDualMap()[cell_id];
    for (index_t ni = 0; ni < static_cast<index_t>(neighs.size()); ++ni) {
      const auto dofs_n = c2d[neighs[ni]];
      Eigen::VectorXd w_n(dofs_n.size());
      for (Eigen::Index k = 0; k < w_n.size(); ++k) {
        w_n[k] = w[dofs_n[k]];
      }
      neigh_ref += integ.getIntegral(&wf_neigh_ref, ni) * w_n;
    }
    EXPECT_LT((integ.getIntegral(&wf_neigh) - neigh_ref).norm(), tol)
        << "cell " << cell_id;

    EXPECT_LT(
        (integ.getIntegral(&wf_constant) - integ.getIntegral(&wf_constant_ref))
            .norm(),
        tol)
        << "cell " << cell_id;
  }
  EXPECT_LT(max_point_gap, tol);
}

TEST(FacePointsNeedNeighTest, Rectangle3x3Tria_P2) {
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {3, 3}, true);
  checkFacePoints(mesh, 2);
}

TEST(FacePointsNeedNeighTest, PeriodicVoronoi_P2) {
  const std::filesystem::path data =
      std::filesystem::path(__FILE__).parent_path() / "../../data/mesh";
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      (data / "mesh_periodic_p0_voronoi.vtu").string());
  checkFacePoints(mesh, 2);
}

}  // namespace
}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
