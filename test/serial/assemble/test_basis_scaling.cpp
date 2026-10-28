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

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace {
using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 3;
constexpr index_t order = 2;

auto readMesh() {
  const std::string path =
      std::filesystem::path(__FILE__).parent_path().string() + "/../../data/";
  return geometry::mesh3d::readVTU<real_t, index_t>(
      path + "mesh/mesh_tet_384p.vtu");
}

// Local integrals of a weak form for every cell (and every neighbour of the
// face forms), with forms that depend on a discrete field u_h
struct Integrals {
  std::vector<Eigen::MatrixXd> cell_lin, cell_grad, face_lin, qfree_cell,
      qfree_face;
  std::vector<std::vector<Eigen::MatrixXd>> face_neigh, face_neigh_field;
  std::vector<real_t> scaling;  // sqrt(det J) of each cell
};

template <bool Scaled, typename Mesh>
Integrals compute(const Mesh& mesh) {
  using FeSpace = fe::FeSpaceModalLegendreDQ<Dim, Scaled>;
  FeSpace fe_space(order);
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();
  using DofHandler = std::decay_t<decltype(dof_handler)>;

  Integrals out;
  for (index_t c = 0; c < mesh.numCells(); ++c) {
    cell_manager.getCell(c);
    out.scaling.push_back(
        std::sqrt(cell_manager.getMapping(c)->jacobianDet({})));
  }

  // the same discrete field in both spaces: the scaled basis is the unscaled
  // one divided by sqrt(det J), so its coefficients are multiplied by it
  la::Vector uh(dof_handler);
  for (index_t c = 0; c < mesh.numCells(); ++c) {
    const auto dofs = dof_handler.getCellToDof()[c];
    for (index_t k = 0; k < dofs.size(); ++k) {
      const real_t coef = std::sin(0.7 * dofs[k] + 0.3);
      uh.setValue(dofs[k], Scaled ? coef * out.scaling[c] : coef);
    }
  }
  uh.compress();

  fe::FeExpressionFeProjection<Dim, FeSpace, DofHandler> p(
      uh, fe_space, dof_handler);
  fe::FeExactExpressionFeProjection<Dim, FeSpace, DofHandler> e(
      uh, fe_space, dof_handler);
  fe::FeGradProjectionExpr<Dim, FeSpace, DofHandler> g(
      uh, fe_space, dof_handler);
  // u_h read on the neighbour side by a user face function, which undoes the
  // neighbour's basis scaling itself
  fe::FeExpressionFacePointsNeedNeigh<Dim> uh_neigh(
      [&uh, &dof_handler](
          const fe::FeValues<Dim>& fv, const fe::CellsType<Dim>&,
          std::vector<double>& vals) {
        const auto& fv_n = fv.neighValues();
        const auto dofs = dof_handler.getCellToDof()[fv_n.getCellId()];
        const auto data = uh.toEigenMap();
        for (std::size_t q = 0; q < vals.size(); ++q) {
          vals[q] = 0.0;
          for (index_t k = 0; k < dofs.size(); ++k) {
            vals[q] += data[dofs[k]] * fv_n.getShapeEval()(k, q);
          }
          vals[q] /= fv_n.basisScaling();
        }
      },
      order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  auto n = fe::normal(fe_space);

  auto wf_cell_lin = p * e * v;
  auto wf_cell_grad = fe::inner(g, fe::grad(v));
  auto wf_face_lin = p * v + fe::inner(n, g) * v;
  auto wf_face_neigh = e * fe::neigh(v);
  auto wf_face_neigh_field = uh_neigh * fe::neigh(v);
  auto wf_qfree_cell = e * u * v;
  auto wf_qfree_face = p * u * v;

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_cell_lin, &wf_cell_grad),
      std::tuple(&wf_face_lin, &wf_face_neigh, &wf_face_neigh_field));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_qfree_cell),
      std::tuple(&wf_qfree_face));

  for (index_t c = 0; c < mesh.numCells(); ++c) {
    int_smplx.integrate(c);
    int_qfree.integrate(c);
    out.cell_lin.push_back(int_smplx.getIntegral(&wf_cell_lin));
    out.cell_grad.push_back(int_smplx.getIntegral(&wf_cell_grad));
    out.face_lin.push_back(int_smplx.getIntegral(&wf_face_lin));
    out.qfree_cell.push_back(int_qfree.getIntegral(&wf_qfree_cell));
    out.qfree_face.push_back(int_qfree.getIntegral(&wf_qfree_face));
    out.face_neigh.emplace_back();
    out.face_neigh_field.emplace_back();
    for (index_t ni = 0; ni < mesh.getDualMap()[c].size(); ++ni) {
      out.face_neigh.back().push_back(
          int_smplx.getIntegral(&wf_face_neigh, ni));
      out.face_neigh_field.back().push_back(
          int_smplx.getIntegral(&wf_face_neigh_field, ni));
    }
  }
  return out;
}

void expectClose(
    const Eigen::MatrixXd& unscaled,
    const Eigen::MatrixXd& rescaled,
    const std::string& what) {
  const real_t ref = std::max(unscaled.cwiseAbs().maxCoeff(), 1.0);
  EXPECT_LT((unscaled - rescaled).cwiseAbs().maxCoeff(), 1e-10 * ref) << what;
}
}  // namespace

// A field u_h inside a weak form must give the same integrals whether or not
// the 3D modal basis is scaled, once the test and trial scaling is undone
TEST(BasisScaling, FieldExpressionsMatchUnscaled) {
  const auto mesh = readMesh();
  const auto ref = compute<false>(mesh);
  const auto scl = compute<true>(mesh);

  for (index_t c = 0; c < mesh.numCells(); ++c) {
    const real_t s = scl.scaling[c];
    const std::string cell = " (cell " + std::to_string(c) + ")";
    expectClose(ref.cell_lin[c], scl.cell_lin[c] * s, "p * e * v" + cell);
    expectClose(ref.cell_grad[c], scl.cell_grad[c] * s, "grad(uh)" + cell);
    expectClose(ref.face_lin[c], scl.face_lin[c] * s, "face p, grad" + cell);
    expectClose(
        ref.qfree_cell[c], scl.qfree_cell[c] * s * s, "qfree e*u*v" + cell);
    expectClose(
        ref.qfree_face[c], scl.qfree_face[c] * s * s, "qfree p*u*v" + cell);
    for (index_t ni = 0; ni < mesh.getDualMap()[c].size(); ++ni) {
      const real_t s_n = scl.scaling[mesh.getDualMap()[c][ni]];
      expectClose(
          ref.face_neigh[c][ni], scl.face_neigh[c][ni] * s_n,
          "e * neigh(v)" + cell);
      expectClose(
          ref.face_neigh_field[c][ni], scl.face_neigh_field[c][ni] * s_n,
          "neighbour u_h * neigh(v)" + cell);
    }
  }
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}
