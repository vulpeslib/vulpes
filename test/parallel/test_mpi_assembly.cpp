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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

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

namespace internal {

using real_t = double;
using index_t = int32_t;
constexpr std::size_t Dim = 3;
using SerialMesh = geometry::Mesh3D<real_t, index_t>;

static inline constexpr std::string_view filename_base =
    "MpiAssembleTest_LaplacianDG3D_SameAsSerial";

// we read the matlab file because is the only one with more
// than two digits of precisions when dumping PETSC matrices
Eigen::MatrixXd readEigenDense(const std::string& filename) {
  std::ifstream in(filename);
  std::string line;
  bool is_matrix = false;
  std::size_t rows = 0, cols = 0;
  std::vector<std::tuple<std::size_t, std::size_t, double>> coords;
  std::vector<double> vals;

  // 1) Scan header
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

  // 2) Read data
  while (std::getline(in, line)) {
    if (line.find(']') != std::string::npos) {
      break;
    }
    if (line.empty() || (line.find('%') != std::string::npos)) {
      continue;
    }
    std::istringstream iss(line);
    if (is_matrix) {
      std::size_t i, j;
      double v;
      iss >> i >> j >> v;
      coords.emplace_back(i - 1, j - 1, v);
    } else {
      double v;
      iss >> v;
      vals.push_back(v);
    }
  }

  // 3) Build output
  if (is_matrix) {
    std::cout << "Build output" << rows << " " << cols << std::endl;
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(rows, cols);
    for (auto& [i, j, v] : coords) {
      M(i, j) += v;
    }
    return M;
  } else {
    std::size_t n = vals.size();
    Eigen::MatrixXd v(n, 1);
    for (std::size_t i = 0; i < n; ++i) {
      v(i, 0) = vals[i];
    }
    return v;
  }
}

template <bool parallel>
auto getMesh() {
  using Mesh = std::conditional_t<
      parallel, geometry::ParallelMesh<SerialMesh>, SerialMesh>;
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../data/";
  std::cout << "path" << path << std::endl;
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

  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);
  dof_handler.finalize();
  la::SparseMatrix system_matrix(dof_handler);
  la::Vector force_vec(dof_handler);

  const auto nOwnedCells = (mpi::root() || parallel) ? mesh.nOwnedCells() : 0;
  for (index_t cell_id = 0; cell_id < nOwnedCells; ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id];

    system_matrix.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
    system_matrix.insertValues(int_qfree.getIntegral(&wf_IA), ii);
    system_matrix.insertValues(int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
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

  const auto base_str = std::string(internal::filename_base);
  const std::string parallel_str = parallel ? "_par" : "_ser";
  system_matrix.save(base_str + parallel_str + "_sys.m", "sys" + parallel_str);
  force_vec.save(base_str + parallel_str + "_rhs.m", "rhs" + parallel_str);
}
}  // namespace internal

// BUG (tracked on branch bugfix/mpi-blocked-matrix-insert): this test
// currently fails, but NOT because parallel assembly is wrong. The
// checked-in golden file test/data/MpiAssembleTest_LaplacianDG3D_
// SameAsSerial_ser_sys.m is stale: regenerating it fresh (run this binary
// at -np 1 with internal::assemble<false>() decommented below) and diffing
// against a genuine 2-rank run shows max abs diff ~1e-12, i.e. plain
// Plain/insertValues assembly across a partition boundary is correct.
// The golden file needs regenerating (or the test needs to stop comparing
// against a checked-in file and generate its own reference in-process, as
// done in test_mpi_assembly_blocked.cpp) before this can be trusted again.
TEST(MpiAssembleTest, LaplacianDG3D_SameAsSerial) {
  // generate reference data with one mpi proc by decommenting
  // internal::assemble<false>();
  std::cout << "Parallel" << std::endl;
  internal::assemble<true>();

  if (mpi::root()) {
    const auto base_str = std::string(internal::filename_base);
    std::filesystem::path parent_path =
        std::filesystem::path(__FILE__).parent_path();
    const std::string data_folder = parent_path.string() + "/../data/";
    std::cout << "path" << data_folder << std::endl;

    const auto sys_par = internal::readEigenDense(base_str + "_par_sys.m");
    std::cout << "done reading parallel" << std::endl;
    const auto sys_ser =
        internal::readEigenDense(data_folder + base_str + "_ser_sys.m");
    std::cout << "done reading serial" << std::endl;

    EXPECT_LT((sys_par - sys_ser).cwiseAbs().maxCoeff(), 1e-11);

    const auto rhs_par = internal::readEigenDense(base_str + "_par_rhs.m");
    const auto rhs_ser =
        internal::readEigenDense(data_folder + base_str + "_ser_rhs.m");
    const Eigen::VectorXd rhs_ser_slice = rhs_ser.topRows(rhs_par.size());
    EXPECT_LT((rhs_par - rhs_ser_slice).cwiseAbs().maxCoeff(), 1e-11);
  }
}

}  // namespace vulpes
