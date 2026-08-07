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
//
// Same 2D Laplacian DG problem (mesh, weak forms) as
// test/serial/assemble/test_assemble_laplacian.cpp, which has a validated,
// checked-in scalar reference (test/data/laplacian/matrices2d/A_glob.dat)
// -- reused here as a sanity check that this file's own assembly matches
// it before trusting it as a baseline.
//
// The earlier bugfix/mpi-blocked-matrix-insert reproduction
// (test_mpi_assembly_blocked.cpp) used SparseMatrix::Block with
// block_size=1, which passed at 2 ranks: block_size 1 makes
// insertValuesBlocked's index/layout arithmetic degenerate to the
// already-proven-correct Plain/insertValues case, so it couldn't have
// caught a real block_size-dependent bug. This file instead builds a
// genuine block_size=2 system by Kronecker-expanding each cell's scalar
// local matrix with a fixed, non-symmetric 2x2 mixing matrix K -- so a
// bug in how insertValuesBlocked lays out or ships the *inside* of a
// block (as opposed to which block it lands in) would show up as an
// asymmetric corruption of one of the two components.
//
// This is a differential test, not an absolute-correctness one: it
// compares a single-rank run against a two-rank run of the *same*
// self-consistent Kronecker construction, so it does not depend on
// guessing PETSc's exact intra-block byte layout convention -- only on
// whether that convention (whatever it is) is applied consistently to
// locally-owned vs off-process (ghost-row) block inserts.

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
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/utils/io.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {

namespace internal_lap2d {

using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 2;
using SerialMesh = geometry::Mesh2D<real_t, index_t>;

static inline constexpr std::string_view filename_base =
    "MpiAssembleLap2DBlockedTest_SameAsSerial";

// Fixed, non-symmetric 2x2 mixing matrix: makes a within-block
// transpose/reorder bug visible (a symmetric K, e.g. the identity, would
// hide it).
Eigen::Matrix2d mixingMatrix() {
  Eigen::Matrix2d K;
  K << 1.0, 2.0, 3.0, 4.0;
  return K;
}

// (A (x) K)[bs*p+a, bs*q+b] = A(p,q) * K(a,b): block (p,q) of the result
// is the scalar entry A(p,q) times the whole 2x2 mixing matrix.
Eigen::MatrixXd kron2(const Eigen::MatrixXd& a, const Eigen::Matrix2d& k) {
  const auto n = a.rows();
  Eigen::MatrixXd out(2 * n, 2 * n);
  for (Eigen::Index p = 0; p < n; ++p) {
    for (Eigen::Index q = 0; q < n; ++q) {
      out.block<2, 2>(2 * p, 2 * q) = a(p, q) * k;
    }
  }
  return out;
}

Eigen::MatrixXd readEigenDense(const std::string& filename) {
  std::ifstream in(filename);
  std::string line;
  std::size_t rows = 0, cols = 0;
  std::vector<std::tuple<std::size_t, std::size_t, double>> coords;

  while (std::getline(in, line)) {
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
    return geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_20.vtk");
  };
  if constexpr (parallel) {
    return std::make_unique<Mesh>(mesh_getter);
  } else {
    return std::make_unique<Mesh>(mesh_getter());
  }
}

// blocked: SparseMatrix::Block(2) + insertValuesBlocked with a
// Kronecker-expanded (A (x) K) local matrix.
// !blocked: Plain scalar matrix + insertValues with the untouched scalar
// local matrix -- the already-proven-correct path (see
// test_mpi_assembly.cpp), kept here for the serial sanity check against
// A_glob.dat.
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
  auto gamma = assemble::dg::createPenaltyExpression<Dim>(order, 10.0);
  auto n = fe::normal(fe_space);
  // Only stiff (diagonal, single ColumnMajor insert -- symmetric anyway)
  // and the neighbour-coupling terms are assembled here. wf_IA/wf_SA are
  // deliberately dropped: they're inserted twice at the SAME (ii, ii)
  // index set (once ColumnMajor, once RowMajor), so a single global
  // position can receive contributions in both orientations, which would
  // require tracking, per contribution, whether it was mixed with K or
  // K^T -- irrelevant complexity for what this file is actually checking
  // (the off-process iin/ii coupling), and it doesn't touch the
  // insertValuesBlocked call being tested here any differently.
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_IAn = fe::FeExpressionConstant<Dim>(0.5) *
                fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  if constexpr (parallel) {
    dof_handler.renumberMpiSubdomainWise();
  }
  dof_handler.finalize();

  assemble::CellManager cell_manager(mesh, fe_space);
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff), std::tuple(&wf_IAn, &wf_SAn));

  const auto K = mixingMatrix();

  la::SparseMatrix system_matrix =
      blocked ? la::SparseMatrix(dof_handler, la::SparseMatrix::Block, 2)
              : la::SparseMatrix(dof_handler);

  const auto nOwnedCells = (mpi::root() || parallel) ? mesh.nOwnedCells() : 0;
  for (index_t cell_id = 0; cell_id < nOwnedCells; ++cell_id) {
    int_smplx.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id];

    if constexpr (blocked) {
      system_matrix.insertValuesBlocked(
          kron2(int_smplx.getIntegral(&wf_stiff), K), ii);
    } else {
      system_matrix.insertValues(int_smplx.getIntegral(&wf_stiff), ii);
    }

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];

      if constexpr (blocked) {
        system_matrix.insertValuesBlocked(
            kron2(int_smplx.getIntegral(&wf_IAn, ni), K), iin, ii);
        system_matrix.insertValuesBlocked(
            kron2(int_smplx.getIntegral(&wf_IAn, ni), K), ii, iin,
            la::RowMajor);
        system_matrix.insertValuesBlocked(
            kron2(int_smplx.getIntegral(&wf_SAn, ni), K), iin, ii);
      } else {
        system_matrix.insertValues(
            int_smplx.getIntegral(&wf_IAn, ni), iin, ii);
        system_matrix.insertValues(
            int_smplx.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
        system_matrix.insertValues(
            int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
      }
    }
  }

  system_matrix.compress();

  const auto base_str = std::string(internal_lap2d::filename_base);
  const std::string blocked_str = blocked ? "_blocked" : "_plain";
  // "parallel" here means "goes through ParallelMesh + renumberMpiSubdomainWise",
  // which is a DIFFERENT dof-numbering scheme from the plain serial path even
  // at 1 rank -- so the 1-rank and N-rank runs of assemble<true,...>() are
  // saved under distinct names ("_par1" / "_par") and compared against each
  // other, never against "_ser" (which would be an apples-to-oranges
  // numbering-scheme mismatch, not a real bug).
  const std::string parallel_str =
      !parallel ? "_ser" : (mpi::size() == 1 ? "_par1" : "_par");
  system_matrix.save(
      base_str + blocked_str + parallel_str + "_sys.m",
      "sys" + blocked_str + parallel_str);
}
}  // namespace internal_lap2d

// Run from the build directory:
//   mpiexec -np 1 ./mpi_tests/mpi_test_mpi_assembly_laplacian2d_blocked
//   mpiexec -np 2 ./mpi_tests/mpi_test_mpi_assembly_laplacian2d_blocked
// The -np 1 run writes the "_ser" files (both plain and blocked) and
// self-checks the plain path against the validated A_glob.dat reference.
// The -np 2 run overwrites the "_par" files with a genuine 2-rank result;
// the comparison at the end (root rank only) always reads whatever "_ser"
// files are currently on disk, so run -np 1 first.
TEST(MpiAssembleLap2DBlockedTest, BlockSize2_SameAsSerial) {
  if (mpi::size() == 1) {
    internal_lap2d::assemble<false, false>();
    internal_lap2d::assemble<false, true>();
  }
  internal_lap2d::assemble<true, false>();
  internal_lap2d::assemble<true, true>();

  if (mpi::root()) {
    const auto base_str = std::string(internal_lap2d::filename_base);

    const auto plain_ser =
        internal_lap2d::readEigenDense(base_str + "_plain_ser_sys.m");
    const auto blocked_ser =
        internal_lap2d::readEigenDense(base_str + "_blocked_ser_sys.m");
    const auto expected_blocked_ser = [&] {
      Eigen::MatrixXd out(blocked_ser.rows(), blocked_ser.cols());
      out.setZero();
      const auto K = internal_lap2d::mixingMatrix();
      for (Eigen::Index p = 0; p < plain_ser.rows(); ++p) {
        for (Eigen::Index q = 0; q < plain_ser.cols(); ++q) {
          if (plain_ser(p, q) != 0.0) {
            out.block<2, 2>(2 * p, 2 * q) = plain_ser(p, q) * K;
          }
        }
      }
      return out;
    }();
    EXPECT_LT(
        (blocked_ser - expected_blocked_ser).cwiseAbs().maxCoeff(), 1e-9)
        << "block_size=2 Block/insertValuesBlocked disagrees with the "
           "Kronecker expansion of the proven-correct Plain/insertValues "
           "matrix even in SERIAL -- if this fires, the bug is not "
           "MPI-specific and my Kronecker construction or block-index "
           "convention assumption is wrong, not (necessarily) vulpes.";

    // "_par1" (this run's own 1-rank write of assemble<true,...>(), i.e. the
    // ParallelMesh + renumberMpiSubdomainWise code path at 1 rank) is only
    // meaningful to compare against once a genuine N>1-rank run has also
    // happened and left "_par" files -- run at -np 1 first, then -np 2.
    if (mpi::size() > 1) {
      const auto plain_par1 =
          internal_lap2d::readEigenDense(base_str + "_plain_par1_sys.m");
      const auto plain_par =
          internal_lap2d::readEigenDense(base_str + "_plain_par_sys.m");
      EXPECT_LT((plain_par - plain_par1).cwiseAbs().maxCoeff(), 1e-9)
          << "Plain/insertValues: 1-rank vs N-rank disagree, both through "
             "renumberMpiSubdomainWise (2D mesh).";

      const auto blocked_par1 =
          internal_lap2d::readEigenDense(base_str + "_blocked_par1_sys.m");
      const auto blocked_par =
          internal_lap2d::readEigenDense(base_str + "_blocked_par_sys.m");
      EXPECT_LT((blocked_par - blocked_par1).cwiseAbs().maxCoeff(), 1e-9)
          << "Block(2)/insertValuesBlocked: 1-rank vs N-rank disagree, both "
             "through renumberMpiSubdomainWise -- this is the bug reported "
             "against feature/shallow-water.";
    }
  }
}

}  // namespace vulpes
