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

// fe::cached: a coefficient stored at the quadrature points integrates
// exactly as the coefficient itself, in volume and face forms, and follows
// changes of the projected field between integrations. The per-cell cache of
// the integrator leaves all integrals unchanged, in every pass.

#include <gtest/gtest.h>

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
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace {

using real_t = double;
using index_t = int32_t;

// vector coefficient with one component per space dimension
template <std::size_t Dim, typename W, typename Half>
auto coefVec(const W& w, const Half& half) {
  if constexpr (Dim == 2) {
    return fe::make_vec(w * w, half * w);
  } else {
    return fe::make_vec(w * w, half * w, w * half);
  }
}

template <typename MeshType>
void fillField(
    la::Vector& vec,
    const dofs::DofHandler<MeshType>& dof_handler,
    double phase) {
  for (index_t i = 0; i < static_cast<index_t>(dof_handler.ndofs()); ++i) {
    vec.setValue(i, std::sin(1.7 * i + phase));
  }
  vec.compress();
}

template <typename MeshType>
void checkCached(const MeshType& mesh, std::size_t order) {
  constexpr std::size_t dim = MeshType::self_dim;
  using FeSpace = fe::FeSpaceModalLegendreDQ<dim>;
  const FeSpace fe_space(order);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();
  assemble::CellManager cell_manager(mesh, fe_space);
  using DofHandlerType = dofs::DofHandler<MeshType>;

  la::Vector w_vec(dof_handler);
  fillField(w_vec, dof_handler, 0.3);
  const fe::FeExpressionFeProjection<dim, FeSpace, DofHandlerType> w(
      w_vec, fe_space, dof_handler);
  const fe::FeExpressionConstant<dim> half(0.5);
  const fe::FeExpressionFaceNormal<dim> nrm;
  const fe::TestFunction<FeSpace> v(fe_space);

  // scalar and vector coefficients, plain and cached
  auto c = w * w + half * w;
  auto f = coefVec<dim>(w, half);
  auto nx = fe::spatial_component<0>(nrm);
  auto wf_vol = c * v;
  auto wf_vol_cached = fe::cached(c) * v;
  auto wf_grad = fe::inner(f, fe::grad(v));
  auto wf_grad_cached = fe::inner(fe::cached(f), fe::grad(v));
  auto wf_face = -(c * nx) * v;
  auto wf_face_cached = fe::cached(-(c * nx)) * v;
  auto wf_neigh = (c * nx) * fe::neigh(v);
  auto wf_neigh_cached = fe::cached(c * nx) * fe::neigh(v);
  assemble::WeakFormIntegratorSimplexify integ(
      mesh, cell_manager,
      std::tuple(&wf_vol, &wf_vol_cached, &wf_grad, &wf_grad_cached),
      std::tuple(&wf_face, &wf_face_cached, &wf_neigh, &wf_neigh_cached));

  const auto same = [&integ](auto* a, auto* b, index_t ni = -1) {
    return (integ.getIntegral(a, ni) - integ.getIntegral(b, ni))
        .cwiseAbs()
        .maxCoeff();
  };
  for (const double phase : {0.3, 1.1}) {
    fillField(w_vec, dof_handler, phase);
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integ.integrate(cell_id);
      EXPECT_EQ(same(&wf_vol, &wf_vol_cached), 0.0) << "cell " << cell_id;
      EXPECT_EQ(same(&wf_grad, &wf_grad_cached), 0.0) << "cell " << cell_id;
      EXPECT_EQ(same(&wf_face, &wf_face_cached), 0.0) << "cell " << cell_id;
      const auto n_neighs =
          static_cast<index_t>(mesh.getDualMap()[cell_id].size());
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        EXPECT_EQ(same(&wf_neigh, &wf_neigh_cached, ni), 0.0)
            << "cell " << cell_id << " neighbour " << ni;
      }
    }
  }
  // the field enters the cached forms: their integrals are not zero
  integ.integrate(0);
  EXPECT_GT(integ.getIntegral(&wf_vol_cached).norm(), 0.0);
}

// integrals of every form over all cells, in `n_passes` passes
template <typename MeshType>
std::vector<Eigen::MatrixXd> integrateAll(
    const MeshType& mesh, std::size_t order, bool cell_cache, int n_passes) {
  constexpr std::size_t dim = MeshType::self_dim;
  using FeSpace = fe::FeSpaceModalLegendreDQ<dim>;
  const FeSpace fe_space(order);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();
  assemble::CellManager cell_manager(mesh, fe_space);
  using DofHandlerType = dofs::DofHandler<MeshType>;
  la::Vector w_vec(dof_handler);
  fillField(w_vec, dof_handler, 0.3);
  const fe::FeExpressionFeProjection<dim, FeSpace, DofHandlerType> w(
      w_vec, fe_space, dof_handler);
  const fe::FeExpressionConstant<dim> half(0.5);
  const fe::FeExpressionFaceNormal<dim> nrm;
  const fe::TestFunction<FeSpace> v(fe_space);
  const auto nx = fe::spatial_component<0>(nrm);
  const auto c = w * w + half * w;
  auto wf_vol = c * v;
  auto wf_grad = fe::inner(coefVec<dim>(w, half), fe::grad(v));
  auto wf_cached = fe::cached(c) * v;
  auto wf_face = -(c * nx) * v;
  auto wf_neigh = (c * nx) * fe::neigh(v);
  assemble::WeakFormIntegratorSimplexify integ(
      mesh, cell_manager, std::tuple(&wf_vol, &wf_grad, &wf_cached),
      std::tuple(&wf_face, &wf_neigh));
  integ.setCellCache(cell_cache);

  std::vector<Eigen::MatrixXd> results;
  for (int pass = 0; pass < n_passes; ++pass) {
    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
      integ.integrate(cell_id);
      results.emplace_back(integ.getIntegral(&wf_vol));
      results.emplace_back(integ.getIntegral(&wf_grad));
      results.emplace_back(integ.getIntegral(&wf_cached));
      results.emplace_back(integ.getIntegral(&wf_face));
      const auto n_neighs =
          static_cast<index_t>(mesh.getDualMap()[cell_id].size());
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        results.emplace_back(integ.getIntegral(&wf_neigh, ni));
      }
    }
  }
  return results;
}

template <typename MeshType>
void checkCellCache(const MeshType& mesh, std::size_t order) {
  const auto plain = integrateAll(mesh, order, false, 1);
  const auto cached = integrateAll(mesh, order, true, 2);
  ASSERT_EQ(cached.size(), 2 * plain.size());
  for (std::size_t i = 0; i < cached.size(); ++i) {
    const auto& ref = plain[i % plain.size()];
    ASSERT_EQ(cached[i].rows(), ref.rows());
    ASSERT_EQ(cached[i].cols(), ref.cols());
    EXPECT_EQ((cached[i] - ref).cwiseAbs().maxCoeff(), 0.0)
        << "pass " << i / plain.size() << " block " << i % plain.size();
  }
}

TEST(CachedExpressionTest, Rectangle3x3Tria_P2) {
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {3, 3}, true);
  checkCached(mesh, 2);
}

TEST(CachedExpressionTest, PeriodicVoronoi_P3) {
  const std::filesystem::path data =
      std::filesystem::path(__FILE__).parent_path() / "../../data/mesh";
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      (data / "mesh_periodic_p0_voronoi.vtu").string());
  checkCached(mesh, 3);
}

TEST(CellCacheTest, Rectangle3x3Tria_P2) {
  const auto mesh = geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {3, 3}, true);
  checkCellCache(mesh, 2);
}

TEST(CellCacheTest, PeriodicVoronoi_P3) {
  const std::filesystem::path data =
      std::filesystem::path(__FILE__).parent_path() / "../../data/mesh";
  const auto mesh = geometry::mesh2d::read<real_t, index_t>(
      (data / "mesh_periodic_p0_voronoi.vtu").string());
  checkCellCache(mesh, 3);
}

TEST(CachedExpressionTest, Cuboid2x2x2Tet_P2) {
  const auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {2, 2, 2}, true);
  checkCached(mesh, 2);
}

TEST(CellCacheTest, Cuboid2x2x2Tet_P2) {
  const auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {2, 2, 2}, true);
  checkCellCache(mesh, 2);
}

TEST(CellCacheTest, Cuboid2x2x2Hex_P2) {
  const auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {2, 2, 2}, false);
  checkCellCache(mesh, 2);
}

TEST(CellCacheTest, Polyhedral48_P2) {
  const std::filesystem::path data =
      std::filesystem::path(__FILE__).parent_path() / "../../data/mesh";
  const auto mesh = geometry::mesh3d::readVTU<real_t, index_t>(
      (data / "mesh_tet_48p.vtu").string());
  checkCellCache(mesh, 2);
}

TEST(CellCacheTest, Cuboid2x2x2Tet_P3) {
  const auto mesh = geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {2, 2, 2}, true);
  checkCellCache(mesh, 3);
}

}  // namespace
}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
