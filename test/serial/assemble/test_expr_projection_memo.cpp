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

// FE projection leaf: the values computed at the quadrature points follow
// the projected vector, however it changes (PETSc operation, writes through
// the local ghosted view), and a leaf used twice in a form gives the same
// result as two leaves, also on a 3D basis scaled by the cell (EnableScaling).

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <type_traits>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace {

using real_t = double;
using index_t = int32_t;

template <typename MeshType, bool Scaled = false>
struct Problem {
  static constexpr std::size_t dim = MeshType::self_dim;
  using FeSpace = fe::FeSpaceModalLegendreDQ<dim, Scaled>;

  explicit Problem(const MeshType& mesh_in, std::size_t order = 2)
      : mesh(mesh_in), fe_space(order), dof_handler(mesh_in) {
    dof_handler.distributeDofs(fe_space);
    dof_handler.finalize();
  }

  const MeshType& mesh;
  FeSpace fe_space;
  dofs::DofHandler<MeshType> dof_handler;
};

template <typename ProblemType>
void fill(la::Vector& vec, const ProblemType& setup) {
  for (index_t i = 0; i < static_cast<index_t>(setup.dof_handler.ndofs());
       ++i) {
    vec.setValue(i, std::sin(1.7 * i + 0.3));
  }
  vec.compress();
}

// the basis scaling reads the mappings of the neighbours: build all cells
template <typename ProblemType>
auto makeCellManager(const ProblemType& setup) {
  assemble::CellManager cell_manager(setup.mesh, setup.fe_space);
  for (index_t i = 0; i < setup.mesh.numCells(); ++i) {
    cell_manager.getCell(i);
  }
  return cell_manager;
}

// integrals over cell 0 of w * v, (w * w) * v with one leaf and with two
template <typename ProblemType>
std::array<Eigen::MatrixXd, 3> integrateCell0(
    const ProblemType& setup, const la::Vector& vec) {
  constexpr std::size_t dim = ProblemType::dim;
  using FeSpace = typename ProblemType::FeSpace;
  using DofHandlerType = decltype(setup.dof_handler);
  using Leaf =
      fe::FeExpressionFeProjection<dim, FeSpace, std::decay_t<DofHandlerType>>;
  const Leaf w(vec, setup.fe_space, setup.dof_handler);
  const Leaf w_a(vec, setup.fe_space, setup.dof_handler);
  const Leaf w_b(vec, setup.fe_space, setup.dof_handler);
  const fe::TestFunction<FeSpace> v(setup.fe_space);
  auto wf_once = w * v;
  auto wf_twice = (w * w) * v;
  auto wf_pair = (w_a * w_b) * v;
  auto cell_manager = makeCellManager(setup);
  assemble::WeakFormIntegratorSimplexify integ(
      setup.mesh, cell_manager, std::tuple(&wf_once, &wf_twice, &wf_pair),
      std::tuple());
  integ.integrate(0);
  return {
      integ.getIntegral(&wf_once), integ.getIntegral(&wf_twice),
      integ.getIntegral(&wf_pair)};
}

// The same integrator integrates cell 0 before and after the vector is
// changed; the second result must be that of a fresh computation.
template <typename ProblemType, typename Change>
void checkFollowsVector(
    const ProblemType& setup, la::Vector& vec, const Change& change) {
  constexpr std::size_t dim = ProblemType::dim;
  using FeSpace = typename ProblemType::FeSpace;
  using DofHandlerType = std::decay_t<decltype(setup.dof_handler)>;
  using Leaf = fe::FeExpressionFeProjection<dim, FeSpace, DofHandlerType>;
  const Leaf w(vec, setup.fe_space, setup.dof_handler);
  const fe::TestFunction<FeSpace> v(setup.fe_space);
  auto wf_once = w * v;
  auto wf_twice = (w * w) * v;
  auto cell_manager = makeCellManager(setup);
  assemble::WeakFormIntegratorSimplexify integ(
      setup.mesh, cell_manager, std::tuple(&wf_once, &wf_twice), std::tuple());

  integ.integrate(0);
  const Eigen::MatrixXd old_once = integ.getIntegral(&wf_once);
  const Eigen::MatrixXd old_twice = integ.getIntegral(&wf_twice);
  change(vec);
  integ.integrate(0);
  const Eigen::MatrixXd new_once = integ.getIntegral(&wf_once);
  const Eigen::MatrixXd new_twice = integ.getIntegral(&wf_twice);

  const auto fresh = integrateCell0(setup, vec);
  EXPECT_EQ((new_once - fresh[0]).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_EQ((new_twice - fresh[1]).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_GT((new_once - old_once).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_GT((new_twice - old_twice).cwiseAbs().maxCoeff(), 0.0);
}

auto testMesh() {
  return geometry::mesh2d::rectangle<real_t, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {3, 3}, true);
}

auto testMesh3D() {
  return geometry::mesh3d::rect_cuboid<real_t, index_t>(
      {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {2, 2, 2}, true);
}

template <bool Scaled = false, typename MeshType>
void checkRepeatedLeaf(const MeshType& mesh) {
  const Problem<MeshType, Scaled> setup(mesh);
  la::Vector vec(setup.dof_handler);
  fill(vec, setup);
  const auto r = integrateCell0(setup, vec);
  EXPECT_EQ((r[1] - r[2]).cwiseAbs().maxCoeff(), 0.0);
  EXPECT_GT(r[1].cwiseAbs().maxCoeff(), 0.0);
}

template <bool Scaled = false, typename MeshType>
void checkPetscOperation(const MeshType& mesh) {
  const Problem<MeshType, Scaled> setup(mesh);
  la::Vector vec(setup.dof_handler);
  fill(vec, setup);
  checkFollowsVector(setup, vec, [](la::Vector& x) { x.scale(1.5); });
}

TEST(ProjectionMemoTest, RepeatedLeafEqualsDistinctLeaves) {
  checkRepeatedLeaf(testMesh());
}

TEST(ProjectionMemoTest, RepeatedLeafEqualsDistinctLeaves3D) {
  checkRepeatedLeaf(testMesh3D());
}

TEST(ProjectionMemoTest, FollowsPetscOperation) {
  checkPetscOperation(testMesh());
}

TEST(ProjectionMemoTest, FollowsPetscOperation3D) {
  checkPetscOperation(testMesh3D());
}

TEST(ProjectionMemoTest, RepeatedLeafEqualsDistinctLeaves3DScaled) {
  checkRepeatedLeaf<true>(testMesh3D());
}

TEST(ProjectionMemoTest, FollowsPetscOperation3DScaled) {
  checkPetscOperation<true>(testMesh3D());
}

TEST(ProjectionMemoTest, FollowsLocalGhostedView) {
  using Mesh2D = geometry::Mesh2D<real_t, index_t>;
  const geometry::ParallelMesh<Mesh2D> pmesh([]() {
    return geometry::mesh2d::rectangle<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {3, 3}, true);
  });
  const Problem setup(pmesh);
  auto vec = la::Vector::createGhosted(setup.dof_handler);
  const auto range = vec.getOwnershipRange();
  for (auto g = range[0]; g < range[1]; ++g) {
    vec.setValue(g, std::sin(1.7 * g + 0.3));
  }
  vec.compress();
  checkFollowsVector(setup, vec, [&setup](la::Vector& x) {
    auto view = x.getLocalGhostedView();
    for (index_t i = 0; i < setup.dof_handler.nOwnedDofs(); ++i) {
      view[i] += 0.25 * (i + 1);
    }
    x.restoreLocalGhostedView();
  });
}

// fe_values outside an integrator is not stamped, so precompute follows the
// vector however it is written; stamped, each new mapping gives fresh values.
TEST(ProjectionMemoTest, PrecomputeFollowsVector) {
  const auto mesh = testMesh();
  const Problem setup(mesh);
  la::Vector vec(setup.dof_handler);
  fill(vec, setup);
  constexpr std::size_t dim = 2;
  using FeSpace = fe::FeSpaceModalLegendreDQ<dim>;
  using Leaf = fe::FeExpressionFeProjection<
      dim, FeSpace, dofs::DofHandler<std::decay_t<decltype(mesh)>>>;
  const Leaf w(vec, setup.fe_space, setup.dof_handler);

  const auto qrule = qrule::QuadratureLibrary<dim, double>::getRule(
      qrule::QuadratureElemType::Simplex, 3);
  fe::FeValues<dim> fe_values;
  fe_values.evalOnReferenceFrame(setup.fe_space.getBasisFast(), *qrule);
  fe_values.setCellId(1);
  const geometry::CartesianMapping<double, dim> mapping(
      Eigen::Vector2d(0.5, 0.5), Eigen::Vector2d(0.5, 0.5));
  fe_values.evalAndApplyMapping(mapping, fe::UpdateValues | fe::UpdateWeights);
  EXPECT_EQ(fe_values.stamp(), 0u);
  const fe::CellsType<dim> cells;

  const auto expected = [&](std::size_t q) {
    const auto dofs = setup.dof_handler.getCellToDof()[1];
    const auto data = vec.toEigenMap();
    double val = 0.0;
    for (Eigen::Index k = 0; k < fe_values.getShapeEval().rows(); ++k) {
      val += data[dofs[k]] * fe_values.getShapeEval()(k, q);
    }
    return val;
  };
  const auto check = [&]() {
    for (std::size_t q = 0; q < qrule->nodes.size(); ++q) {
      EXPECT_DOUBLE_EQ(w.evaluate(fe_values, 0, 0, q), expected(q));
    }
  };
  w.precompute(fe_values, cells);
  check();
  const double first = w.evaluate(fe_values, 0, 0, 0);
  vec.scale(2.0);
  w.precompute(fe_values, cells);
  check();
  EXPECT_NE(w.evaluate(fe_values, 0, 0, 0), first);

  const double second = w.evaluate(fe_values, 0, 0, 0);
  vec.setValue(setup.dof_handler.getCellToDof()[1][0], 5.0);
  w.precompute(fe_values, cells);
  check();
  EXPECT_NE(w.evaluate(fe_values, 0, 0, 0), second);
  vec.compress();

  fe_values.setStampEnabled(true);
  fe_values.evalAndApplyMapping(mapping, fe::UpdateValues | fe::UpdateWeights);
  EXPECT_NE(fe_values.stamp(), 0u);
  vec.scale(0.5);
  w.precompute(fe_values, cells);
  check();
}

}  // namespace
}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
