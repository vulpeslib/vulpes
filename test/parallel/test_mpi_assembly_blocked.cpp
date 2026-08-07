// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

// Bug reproduction, tracked on branch bugfix/mpi-blocked-matrix-insert.
// CONFIRMED FAILING at 2+ ranks -- see EXPECT_LT below.
//
// Identical to test_mpi_assembly.cpp (same mesh, same weak forms), except
// the system matrix is declared as SparseMatrix::Block with block_size 1
// and assembled with insertValuesBlocked instead of insertValues, and
// dof_handler.renumberMpiSubdomainWise() is called before finalize() (as
// examples/assembly/laplacian/MPI/lap_dg_2d_mpi_main.cpp and the reported
// shallow-water setup both do). Since block_size is 1, Plain/insertValues
// and Block(1)/insertValuesBlocked are mathematically identical operations,
// so any disagreement between them is a real bug, not a legitimate
// block-size effect.
//
// Two earlier "clean" versions of this file passed at 2 ranks and were
// wrong to: (1) it originally didn't call renumberMpiSubdomainWise() at
// all -- without it, DofHandler::hasRenumbering() is false and
// SparseMatrix::init() skips preallocation entirely (see sparse_matrix.hpp
// init(): `if (parallel && !hasRenumbering()) return;`), which apparently
// sidesteps the bug; (2) the neighbour-loop insertValuesBlocked calls had
// their (iin, ii) argument order and ColumnMajor/RowMajor orientation
// swapped relative to the actual reported code -- with the order swapped,
// the off-process row happened to always get la::RowMajor, which does not
// trigger the bug. Only iin/ii-with-default-ColumnMajor on the off-process
// row does. Both are fixed below; the test now fails as expected.
//
// Comparison is done WITHIN a single assemble<true,...>() rank count
// (plain vs blocked, same run), not against a separately-generated serial
// reference: renumberMpiSubdomainWise() makes the dof numbering depend on
// the partition, so comparing across different rank counts or against a
// non-ParallelMesh serial run is comparing the same matrix under two
// different permutations, not a meaningful check.

#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <unsupported/Eigen/SparseExtra>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {

namespace internal_blocked {

using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 3;
using SerialMesh = geometry::Mesh3D<real_t, index_t>;

static inline constexpr std::string_view filename_base =
    "MpiAssembleBlockedTest_LaplacianDG3D_SameAsSerial";

Eigen::MatrixXd readEigenDense(const std::string& filename) {
  std::ifstream in(filename);
  std::string line;
  bool is_matrix = false;
  std::size_t rows = 0, cols = 0;
  std::vector<std::tuple<std::size_t, std::size_t, double>> coords;

  while (std::getline(in, line)) {
    if (line.find("%Mat Object") != std::string::npos) {
      is_matrix = true;
    }
    if (const auto idx = line.find("% Size = "); idx != std::string::npos) {
      std::istringstream iss(line.substr(idx + 8));
      iss >> rows >> cols;
    }
    if (line.find('[') != std::string::npos) {
      break;
    }
  }

  while (std::getline(in, line)) {
    if (line.find(']') != std::string::npos) {
      break;
    }
    if (line.empty() || (line.find('%') != std::string::npos)) {
      continue;
    }
    std::istringstream iss(line);
    std::size_t i, j;
    double v;
    iss >> i >> j >> v;
    coords.emplace_back(i - 1, j - 1, v);
  }

  Eigen::MatrixXd M = Eigen::MatrixXd::Zero(rows, cols);
  for (auto& [i, j, v] : coords) {
    M(i, j) += v;
  }
  return M;
}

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

// blocked: if true, use SparseMatrix::Block + insertValuesBlocked
// (block_size 1); if false, use Plain + insertValues. Everything else
// (mesh, weak forms, insertion pattern) is identical.
template <bool parallel, bool blocked>
void assemble() {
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
  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  if constexpr (parallel) {
    dof_handler.renumberMpiSubdomainWise();
  }
  dof_handler.finalize();

  la::SparseMatrix system_matrix =
      blocked ? la::SparseMatrix(dof_handler, la::SparseMatrix::Block, 1)
              : la::SparseMatrix(dof_handler);

  const auto nOwnedCells = (mpi::root() || parallel) ? mesh.nOwnedCells() : 0;
  for (index_t cell_id = 0; cell_id < nOwnedCells; ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id];

    if constexpr (blocked) {
      system_matrix.insertValuesBlocked(int_qfree.getIntegral(&wf_stiff), ii);
      system_matrix.insertValuesBlocked(int_qfree.getIntegral(&wf_IA), ii);
      system_matrix.insertValuesBlocked(
          int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
      system_matrix.insertValuesBlocked(int_qfree.getIntegral(&wf_SA), ii);
    } else {
      system_matrix.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
      system_matrix.insertValues(int_qfree.getIntegral(&wf_IA), ii);
      system_matrix.insertValues(
          int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
      system_matrix.insertValues(int_qfree.getIntegral(&wf_SA), ii);
    }

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];

      // Argument order/orientation matches the report exactly: off-process
      // row (iin) first with default ColumnMajor, own row (ii) with
      // explicit RowMajor -- swapping this (as an earlier version of this
      // file did) changes which orientation lands on the off-process row
      // and silently avoids the actual bug.
      if constexpr (blocked) {
        system_matrix.insertValuesBlocked(
            int_qfree.getIntegral(&wf_IAn, ni), iin, ii);
        system_matrix.insertValuesBlocked(
            int_qfree.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
        system_matrix.insertValuesBlocked(
            int_qfree.getIntegral(&wf_SAn, ni), iin, ii);
      } else {
        system_matrix.insertValues(
            int_qfree.getIntegral(&wf_IAn, ni), iin, ii);
        system_matrix.insertValues(
            int_qfree.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
        system_matrix.insertValues(
            int_qfree.getIntegral(&wf_SAn, ni), iin, ii);
      }
    }
  }

  system_matrix.compress();

  const auto base_str = std::string(internal_blocked::filename_base);
  const std::string blocked_str = blocked ? "_blocked" : "_plain";
  const std::string parallel_str = parallel ? "_par" : "_ser";
  system_matrix.save(
      base_str + blocked_str + parallel_str + "_sys.m",
      "sys" + blocked_str + parallel_str);
}
}  // namespace internal_blocked

// Single run, any rank count (including 1):
//   mpiexec -np <N> ./mpi_tests/mpi_test_mpi_assembly_blocked
// Compares Plain/insertValues against Block(1)/insertValuesBlocked WITHIN
// the same assemble<parallel,...>() rank count, rather than across a
// separate serial run: once renumberMpiSubdomainWise() is applied (gated
// on `parallel`, i.e. for any N including N=1 through ParallelMesh), the
// resulting dof numbering depends on the partition, so a raw index-by-index
// comparison against a *different* run (e.g. a true, non-ParallelMesh
// serial run, or a different rank count) is meaningless even for correct
// code -- it's comparing the same physical matrix under two different
// permutations, not detecting a bug. Comparing plain vs blocked at the SAME
// rank count sidesteps this: block_size=1 means both matrices share
// identical dof numbering by construction (same dof_handler machinery,
// same deterministic partition/renumbering), so any disagreement here is a
// real assembly bug, independent of rank count.
TEST(MpiAssembleBlockedTest, LaplacianDG3D_BlockedVsPlain_SameRun) {
  internal_blocked::assemble<true, false>();
  internal_blocked::assemble<true, true>();

  if (mpi::root()) {
    const auto base_str = std::string(internal_blocked::filename_base);

    const auto plain_par =
        internal_blocked::readEigenDense(base_str + "_plain_par_sys.m");
    const auto blocked_par =
        internal_blocked::readEigenDense(base_str + "_blocked_par_sys.m");
    EXPECT_LT((plain_par - blocked_par).cwiseAbs().maxCoeff(), 1e-9)
        << "Block(1)/insertValuesBlocked disagrees with Plain/insertValues "
           "at " << mpi::size() << " rank(s), both through "
           "renumberMpiSubdomainWise -- this is the bug reported against "
           "feature/shallow-water.";
  }
}

}  // namespace vulpes
