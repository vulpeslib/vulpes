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

// Bug reproduction, tracked on branch bugfix/mpi-blocked-matrix-insert.
//
// Direct copy of lap_dg_2d_mpi_main.cpp with the ONLY changes being the
// ones reported by the student: A is declared as a SparseMatrix::Block
// with block_size 1 instead of Plain, and every A.insertValues(...) call
// becomes A.insertValuesBlocked(...) (dGA and Mprj are left untouched, as
// in the report). A dense dump of A right after compress() is added so
// serial and MPI runs can be diffed directly, the same way the student
// compared them. Everything else -- mesh, weak forms, solve, error,
// export -- is identical to the original example.
//
// Usage (from the build directory), matching the original example:
//   ./lap_dg_2d_mpi_main_blockrepro <path/to/lap_2d_mpi_parameters.json>
//   mpiexec -np 2 ./lap_dg_2d_mpi_main_blockrepro <same json>
// Compare the two dumped lap2d_block_repro_A_<N>r.m files.

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>

#include "examples/assembly/laplacian/MPI/lap_mpi_common.hpp"
#include "examples/assembly/laplacian/lap_common.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

constexpr std::size_t dim = 2;
using scalar_t = double;
using index_t = int32_t;
using namespace vulpes;
using MeshType = geometry::Mesh2D<scalar_t, index_t>;

MeshType getMesh(const lap_example::LapMpiConfigResolved& cfg) {
  const std::string& mesh_kind = cfg.mesh_kind;
  const index_t nel = cfg.nel;

  if (mesh_kind == "load_file") {
    if (cfg.mesh_file.empty()) {
      std::cout << "ERROR: mesh_kind='load_file' requires a non-empty "
                   "'mesh_file'.\n";
      lap_mpi_example::abortMpi();
    }
    if (!std::filesystem::exists(cfg.mesh_file)) {
      std::cout << "ERROR: mesh_file '" << cfg.mesh_file
                << "' does not exist.\n";
      lap_mpi_example::abortMpi();
    }
    std::cout << "Reading mesh from: " << cfg.mesh_file << "\n";
    return geometry::mesh2d::read<scalar_t, index_t>(cfg.mesh_file);
  }
  if (mesh_kind == "tria") {
    return geometry::mesh2d::rectangle<scalar_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {nel, nel}, true);
  }
  if (mesh_kind == "sqr") {
    return geometry::mesh2d::rectangle<scalar_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {nel, nel}, false);
  }
  if (mesh_kind == "poly_meshes") {
    const std::string path = vulpes::getVulpesRoot() +
                             "/test/data/mesh/Mesh_P_" + std::to_string(nel) +
                             ".vtk";
    if (!std::filesystem::exists(path)) {
      std::cout << "ERROR: mesh file '" << path << "' does not exist.\n";
      lap_mpi_example::abortMpi();
    }
    return geometry::mesh2d::read<scalar_t, index_t>(path);
  }

  std::cout << "ERROR: unsupported mesh kind '" << mesh_kind
            << "' in this reproduction (only tria/sqr/poly_meshes/load_file "
               "are wired up).\n";
  lap_mpi_example::abortMpi();
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc > 1 && lap_example::detail::isHelpFlag(argv[1])) {
    lap_mpi_example::printUsage2DMpi(argv[0]);
    return 0;
  }

  const auto cfg = lap_example::parseMpiLapParameters(argc, argv);
  const index_t order = (cfg.order >= 1 && cfg.order <= 16) ? cfg.order : 1;
  const index_t nel = cfg.nel;
  const index_t dof_distrib_type = cfg.dof_distrib_type;

  std::cout << "[blockrepro] order=" << order << " mesh_kind=" << cfg.mesh_kind
            << " nel=" << nel << " ranks=" << mpi::size() << std::endl;

  geometry::ParallelMesh<MeshType> mesh([&]() { return getMesh(cfg); });

  fe::FeSpaceModalLegendreDQ<dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<dim> force(
      [](const auto& pt) {
        return 8.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]);
      },
      order + 2);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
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
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_rhs_exact = u_exact_expr * v;

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  if (dof_distrib_type == 2) {
    dof_handler.renumberMpiSubdomainWise();
  } else if (dof_distrib_type != 0) {
    std::cout << "ERROR: unsupported dof_distrib_type " << dof_distrib_type
              << ". Supported values are 0 and 2.\n";
    lap_mpi_example::abortMpi();
  }
  dof_handler.finalize();

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  // ---- The only change from lap_dg_2d_mpi_main.cpp starts here ----
  la::SparseMatrix A(dof_handler, la::SparseMatrix::Block, 1);
  // ---- (dGA, Mprj stay Plain, as in the report) ----
  la::SparseMatrix dGA(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  for (index_t cell_id = 0; cell_id < mesh.nOwnedCells(); ++cell_id) {
    int_qfree.integrate(cell_id);
    int_smplx.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id];

    A.insertValuesBlocked(int_qfree.getIntegral(&wf_stiff), ii);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass), ii);

    A.insertValuesBlocked(int_qfree.getIntegral(&wf_IA), ii);
    A.insertValuesBlocked(int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA), ii);
    A.insertValuesBlocked(int_qfree.getIntegral(&wf_SA), ii);

    rhs.insertValues(int_smplx.getIntegral(&wf_F), ii);
    rhs_exact.insertValues(int_smplx.getIntegral(&wf_rhs_exact), ii);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];
      A.insertValuesBlocked(int_smplx.getIntegral(&wf_IAn, ni), iin, ii);
      A.insertValuesBlocked(
          int_smplx.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
      A.insertValuesBlocked(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
      dGA.insertValues(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
    }
  }
  // ---- The only change from lap_dg_2d_mpi_main.cpp ends here ----

  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();

  // Dump A for direct serial-vs-parallel comparison, exactly what the
  // student did by hand.
  A.save(
      "lap2d_block_repro_A_" + std::to_string(mpi::size()) + "r.m",
      "A_" + std::to_string(mpi::size()) + "r");
  rhs.save(
      "lap2d_block_repro_rhs_" + std::to_string(mpi::size()) + "r.m",
      "rhs_" + std::to_string(mpi::size()) + "r");

  std::cout << "Solve linear system" << std::endl;
  la::LinearSolver solver(la::LinearSolver::CG, la::LinearSolver::BlockJacobi);
  solver.setTolerances(1e-10, 1e-12, PETSC_DEFAULT, 10000);
  solver.setOperators(A);
  solver.solve(rhs, x);
  solver.printConvergenceInfo();

  la::Vector residual_vec(dof_handler);
  A.vmult(x, residual_vec);
  residual_vec.add(-1.0, rhs);
  std::cout << "residual: " << residual_vec.norm() << std::endl;

  la::Vector u_exact(dof_handler);
  la::LinearSolver solver_mass(
      la::LinearSolver::CG, la::LinearSolver::BlockJacobi);
  solver_mass.setTolerances(1e-12, 1e-14, PETSC_DEFAULT, 10000);
  solver_mass.setOperators(Mprj);
  solver_mass.solve(rhs_exact, u_exact);

  std::cout << "L2 Error (matrix-based): "
            << assemble::dg::computeError(dof_handler, x, u_exact, Mprj)
            << std::endl;
  std::cout << "H1 Semi-error (matrix-based): "
            << assemble::dg::computeError(dof_handler, x, u_exact, dGA)
            << std::endl;

  return 0;
}
