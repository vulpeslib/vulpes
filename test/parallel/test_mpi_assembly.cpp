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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {

namespace internal {

using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 3;
using SerialMesh = geometry::Mesh3D<real_t, index_t>;

struct AssemblyResult {
  Eigen::MatrixXd matrix;
  Eigen::VectorXd rhs;
  std::vector<int> native_to_canonical;
};

template <bool parallel>
auto getMesh() {
  using Mesh = std::conditional_t<
      parallel, geometry::ParallelMesh<SerialMesh>, SerialMesh>;
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../data/";
  const auto mesh_getter = [&]() {
    return geometry::mesh3d::readVTU<real_t, index_t>(
        path + "mesh/mesh_tet_384p.vtu");
  };

  if constexpr (parallel) {
    return std::make_unique<Mesh>(mesh_getter);
  } else {
    return std::make_unique<Mesh>(mesh_getter());
  }
}

template <bool parallel>
AssemblyResult assemble() {
  using Mesh = std::conditional_t<
      parallel, geometry::ParallelMesh<SerialMesh>, SerialMesh>;

  std::unique_ptr<Mesh> mesh_ptr = getMesh<parallel>();
  Mesh& mesh = *mesh_ptr;

  const index_t order = 2;

  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<Dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<Dim> force(
      [](const auto& pt) {
        return 12.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]) * std::sin(2 * M_PI * pt[2]);
      },
      order);
  fe::FeExpressionFunctionWrapper<Dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]) *
               std::sin(2 * M_PI * pt[2]);
      },
      order);
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  const auto n_basis = static_cast<index_t>(fe_space.getBasis().size());
  const Eigen::Index n_total =
      static_cast<Eigen::Index>(mesh.nEntity(Dim)) * n_basis;
  AssemblyResult result;
  result.rhs = Eigen::VectorXd::Zero(n_total);

  if constexpr (parallel) {
    assemble::WeakFormIntegratorQFree int_qfree(
        mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
        std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

    const auto check_integrators_match = [&](auto wf, index_t nid = 0) {
      const double err =
          (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf, nid))
              .cwiseAbs()
              .maxCoeff();
      EXPECT_NEAR(err, 0.0, 1e-10);
    };

    // Map PETSc DoFs to (original global cell, local modal basis). This
    // keeps the comparison valid if the partition or DoF numbering changes.
    result.native_to_canonical.assign(n_total, -1);
    dofs::DofHandler dof_handler(mesh);
    dof_handler.distributeDofs(fe_space);
    dof_handler.finalize();
    la::SparseMatrix system_matrix(dof_handler);
    la::Vector force_vec(dof_handler);

    const auto nOwnedCells = mesh.nOwnedCells();
    for (index_t cell_id = 0; cell_id < nOwnedCells; ++cell_id) {
      int_smplx.integrate(cell_id);
      int_qfree.integrate(cell_id);
      const auto ii = dof_handler.getCellToDof()[cell_id];
      for (index_t j = 0; j < n_basis; ++j) {
        result.native_to_canonical[ii[j]] =
            mesh.localToGlobal(Dim)[cell_id] * n_basis + j;
      }

      system_matrix.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
      system_matrix.insertValues(int_qfree.getIntegral(&wf_IA), ii);
      system_matrix.insertValues(
          int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
      system_matrix.insertValues(int_qfree.getIntegral(&wf_SA), ii);

      force_vec.insertValues(int_smplx.getIntegral(&wf_F), ii);
      force_vec.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);

      check_integrators_match(&wf_stiff);
      check_integrators_match(&wf_mass);
      check_integrators_match(&wf_IA);
      check_integrators_match(&wf_SA);

      const auto n_neighs = mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
        const auto iin = dof_handler.getCellToDof()[neigh_cell_id];

        system_matrix.insertValues(int_qfree.getIntegral(&wf_IAn, ni), iin, ii);
        system_matrix.insertValues(
            int_qfree.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
        system_matrix.insertValues(int_qfree.getIntegral(&wf_SAn, ni), iin, ii);

        check_integrators_match(&wf_IAn, ni);
        check_integrators_match(&wf_SAn, ni);
      }
    }

    system_matrix.compress();
    force_vec.compress();

    result.matrix = system_matrix.toEigenDense();
    const auto range = force_vec.getOwnershipRange();
    for (PetscInt i = range[0]; i < range[1]; ++i) {
      result.rhs[i] = force_vec.getValue(i);
    }
    // toEigenDense() contains only the locally owned rows.
    MPI_Reduce(
        mpi::root() ? MPI_IN_PLACE : result.matrix.data(), result.matrix.data(),
        static_cast<int>(result.matrix.size()), MPI_DOUBLE, MPI_SUM, 0,
        PETSC_COMM_WORLD);
    MPI_Reduce(
        mpi::root() ? MPI_IN_PLACE : result.rhs.data(), result.rhs.data(),
        static_cast<int>(result.rhs.size()), MPI_DOUBLE, MPI_SUM, 0,
        PETSC_COMM_WORLD);
    MPI_Reduce(
        mpi::root() ? MPI_IN_PLACE : result.native_to_canonical.data(),
        result.native_to_canonical.data(), static_cast<int>(n_total), MPI_INT,
        MPI_MAX, 0, PETSC_COMM_WORLD);
  } else {
    // Build a fresh serial reference using Simplexify and Eigen, independently
    // of the parallel QFree/PETSc matrix assembly. No PETSc objects or MPI
    // collectives are created here, so only the root rank needs to run it.
    result.matrix = Eigen::MatrixXd::Zero(n_total, n_total);
    const auto add_matrix = [&](const auto& values, index_t row_cell,
                                index_t col_cell, bool transpose = false) {
      for (index_t i = 0; i < n_basis; ++i) {
        for (index_t j = 0; j < n_basis; ++j) {
          result.matrix(row_cell * n_basis + i, col_cell * n_basis + j) +=
              transpose ? values(j, i) : values(i, j);
        }
      }
    };
    for (index_t cell_id = 0; cell_id < mesh.nOwnedCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      add_matrix(int_smplx.getIntegral(&wf_stiff), cell_id, cell_id);
      add_matrix(int_smplx.getIntegral(&wf_IA), cell_id, cell_id);
      add_matrix(int_smplx.getIntegral(&wf_IA), cell_id, cell_id, true);
      add_matrix(int_smplx.getIntegral(&wf_SA), cell_id, cell_id);
      result.rhs.segment(cell_id * n_basis, n_basis) +=
          int_smplx.getIntegral(&wf_F) + int_smplx.getIntegral(&wf_F_dirichlet);
      const auto n_neighs = mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neighbour = mesh.getDualMap()[cell_id][ni];
        add_matrix(int_smplx.getIntegral(&wf_IAn, ni), neighbour, cell_id);
        add_matrix(
            int_smplx.getIntegral(&wf_IAn, ni), cell_id, neighbour, true);
        add_matrix(int_smplx.getIntegral(&wf_SAn, ni), neighbour, cell_id);
      }
    }
  }
  return result;
}

}  // namespace internal

TEST(MpiAssembleTest, LaplacianDG3D_SameAsSerial) {
  const auto distributed = internal::assemble<true>();
  if (!mpi::root()) {
    return;
  }
  const auto reference = internal::assemble<false>();
  const Eigen::Index n = reference.rhs.size();
  ASSERT_GT(n, 0);
  ASSERT_EQ(distributed.matrix.rows(), n);
  ASSERT_EQ(distributed.matrix.cols(), n);
  ASSERT_EQ(distributed.rhs.size(), n);
  ASSERT_EQ(
      distributed.native_to_canonical.size(), static_cast<std::size_t>(n));
  ASSERT_TRUE(distributed.matrix.allFinite());
  ASSERT_TRUE(distributed.rhs.allFinite());
  ASSERT_TRUE(reference.matrix.allFinite());
  ASSERT_TRUE(reference.rhs.allFinite());

  std::vector<bool> seen(n, false);
  for (Eigen::Index i = 0; i < n; ++i) {
    const int canonical = distributed.native_to_canonical[i];
    ASSERT_GE(canonical, 0) << "Missing native DoF " << i;
    ASSERT_LT(canonical, n);
    ASSERT_FALSE(seen[canonical]) << "Duplicate canonical DoF " << canonical;
    seen[canonical] = true;
  }

  double matrix_error = 0.0;
  double rhs_error = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const int ri = distributed.native_to_canonical[i];
    rhs_error =
        std::max(rhs_error, std::abs(distributed.rhs[i] - reference.rhs[ri]));
    for (Eigen::Index j = 0; j < n; ++j) {
      const int cj = distributed.native_to_canonical[j];
      matrix_error = std::max(
          matrix_error,
          std::abs(distributed.matrix(i, j) - reference.matrix(ri, cj)));
    }
  }
  EXPECT_LT(matrix_error, 1e-11);
  EXPECT_LT(rhs_error, 1e-11);
}

}  // namespace vulpes
