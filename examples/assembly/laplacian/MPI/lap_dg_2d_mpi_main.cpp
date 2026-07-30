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

// ========== WEAK FORM FORMULATION ==========
// Problem: DG Method for Laplacian problem with Exact Solution
// Domain: [0,1] x [0,1] with Dirichlet boundary conditions
// Mesh: Distributed triangular, quadrilateral, or polygonal cells
// FE Space: Discontinuous Galerkin with modal Legendre basis
// on bounding box
//
// Exact Solution: u(x,y) = sin(2*pi*x)*sin(2*pi*y)
// Forcing Term: f(x,y) = 8*pi^2*sin(2*pi*x)*sin(2*pi*y)
//
// Bilinear Forms (A = A_cell + A_interior + A_symmetric):
//   A_cell:      a_K(u,v) = int_{K} grad(u) dot grad(v) dx
//   A_interior:  a_int(u,v) = int_{dK^-} (bc*grad(u) dot n_hat)*v ds
//   (interior average) A_symmetric: a_sym(u,v) = gamma*int_{dK^-} u*v ds
//   (penalty term)
//     where gamma = 10*order (penalty parameter)
//     and bc = -1 on boundary (no neighbor), -0.5 on interior (has neighbor)
//
// Neighbor Coupling Terms:
//   a_neigh_int: a_int_neigh(u,v) = 0.5*int_{e} (grad(u) dot n_hat)*v_neigh
//   ds a_neigh_sym: a_sym_neigh(u,v) = -gamma*int_{e} u*v_neigh ds
//     where e is the internal face
//
// Linear Forms (L = L_volume + L_boundary):
//   L_volume: l(v) = int_{K} f*v dx
//   L_bound:  l_bound(v) = int_{dK^-} u_exact*(gamma*v - grad(v) dot n_hat)
//   ds (Dirichlet BC enforcement)
//
// Final Discrete Problem:
//   Find u_h in V_h such that:
//   A(u_h, v_h) = L(v_h)  for all v_h in V_h
// ========================================
//
// This is a single-run example (one mesh per run), not a convergence
// study. See README.md in this directory for why, and for the list of
// known limitations/TODOs (ParMETIS agglomeration, distributed
// agglomerated mesh pipeline, MPI-reduced integral/jump errors, periodic
// meshes).
// ========================================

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

// Builds the single mesh requested by cfg.mesh_kind. Only called on rank 0
// (ParallelMesh's generator lambda is rank-0-only), which is safe: none of
// the kinds below involve MPI collective calls. 'kway_metis'/'bisect_metis'
// and periodic kinds are not implemented yet, see README.md.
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
    std::cout << "WARNING: mesh_kind='load_file' ignores 'nel' (nel=" << nel
              << ").\n";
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
  if (mesh_kind == "kway_kmeans") {
    geometry::KMeansAgglomeration<MeshType> kmeans(
        geometry::KMeansAlgType::Base, 1000, 1e-4);
    const auto tmp = geometry::mesh2d::rectangle<scalar_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);
    return kmeans.agglomerate(
        tmp, geometry::MethodType::DirectKWay, nel * nel)[0];
  }
  if (mesh_kind == "bisect_kmeans") {
    geometry::KMeansAgglomeration<MeshType> kmeans(
        geometry::KMeansAlgType::Base, 1000, 1e-4);
    const auto tmp = geometry::mesh2d::rectangle<scalar_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);
    return kmeans.agglomerate(
        tmp, geometry::MethodType::BisectNRef, nel,
        /*return_hierarchy=*/false)[0];
  }
  if (mesh_kind == "bisect_gnn") {
    const std::string model_dir =
        vulpes::getVulpesRoot() + "/vulpes/geometry/gnn_models/";
    geometry::GNNAgglomeration<MeshType> gnn_agg(
        model_dir, geometry::SAGEType::Base);
    const auto tmp = geometry::mesh2d::rectangle<scalar_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);
    return gnn_agg.agglomerate(
        tmp, geometry::MethodType::BisectNRef, nel,
        /*return_hierarchy=*/false)[0];
  }
  if (mesh_kind == "kway_metis" || mesh_kind == "bisect_metis") {
    std::cout << "ERROR: mesh kind '" << mesh_kind
              << "' (ParMETIS agglomeration) is not yet supported for the "
                 "MPI 2D example. See README.md for details.\n";
    lap_mpi_example::abortMpi();
  }

  std::cout << "ERROR: unknown mesh kind '" << mesh_kind << "'\n";
  lap_mpi_example::printMeshKindOptions2DMpi();
  lap_mpi_example::abortMpi();
}

struct ProbInfo {
  double errL2;
  double errH1;
};

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc > 1 && lap_example::detail::isHelpFlag(argv[1])) {
    lap_mpi_example::printUsage2DMpi(argv[0]);
    return 0;
  }

  const auto cfg = lap_example::parseMpiLapParameters(argc, argv);

  const index_t order = (cfg.order >= 1 && cfg.order <= 16) ? cfg.order : 1;
  if (order != cfg.order) {
    std::cout << "WARNING: order " << cfg.order
              << " out of range [1, 16], clamped to 1\n";
  }
  const std::string& mesh_kind = cfg.mesh_kind;
  const index_t nel = cfg.nel;
  const index_t dof_distrib_type = cfg.dof_distrib_type;

  std::cout << "order: " << order << "\n";
  std::cout << "mesh_kind: " << mesh_kind << "\n";
  std::cout << "nel: " << nel << "\n";
  std::cout << "dof_distrib_type: " << dof_distrib_type << "\n";
  std::cout << "output_path: " << cfg.output_path << "\n";
  std::cout << "Solving with P" << order << "\n";

  Profiler::start("execution");

  std::cout << "Init parallel 2D mesh" << std::endl;
  geometry::ParallelMesh<MeshType> mesh([&]() { return getMesh(cfg); });

  std::cout << "owned cells: " << mesh.nOwnedCells() << std::endl;
  std::cout << "global cells: " << mesh.nEntity(dim) << std::endl;

  std::cout << "Creating FE space and weak forms" << std::endl;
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

  std::cout << "Init cell manager" << std::endl;
  assemble::CellManager cell_manager(mesh, fe_space);
  std::cout << "Init dof handler" << std::endl;
  dofs::DofHandler dof_handler(mesh);
  std::cout << "Distributing dofs" << std::endl;
  dof_handler.distributeDofs(fe_space);

  if (dof_distrib_type == 2) {
    dof_handler.renumberMpiSubdomainWise();
  } else if (dof_distrib_type == 0) {
    if (mpi::root()) {
      std::cout
          << "WARNING: dof_distrib_type=0 leaves the default DoF numbering. "
          << "Assembly and solve can work through PETSc communication, but "
          << "local-only submesh projection requires owned-cell coefficients "
          << "to be locally owned and may fail. For MPI-DG export, prefer "
          << "dof_distrib_type=2.\n";
    }
  } else {
    std::cout << "ERROR: unsupported dof_distrib_type " << dof_distrib_type
              << ". Supported values are 0 and 2.\n";
    lap_mpi_example::abortMpi();
  }

  dof_handler.finalize();

  std::cout << "Init integrators" << std::endl;
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  std::cout << "Init LA structures" << std::endl;
  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  std::cout << "Start assembly" << std::endl;
  for (index_t cell_id = 0; cell_id < mesh.nOwnedCells(); ++cell_id) {
    Profiler::startInterval("integration");
    int_qfree.integrate(cell_id);
    int_smplx.integrate(cell_id);
    Profiler::stopInterval("integration");

    const auto ii = dof_handler.getCellToDof()[cell_id];

    Profiler::startInterval("insertion");
    A.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass), ii);

    A.insertValues(int_qfree.getIntegral(&wf_IA), ii);
    A.insertValues(int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA), ii);
    A.insertValues(int_qfree.getIntegral(&wf_SA), ii);

    rhs.insertValues(int_smplx.getIntegral(&wf_F), ii);
    rhs_exact.insertValues(int_smplx.getIntegral(&wf_rhs_exact), ii);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni), iin, ii);
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
      dGA.insertValues(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
    }
    Profiler::stopInterval("insertion");
  }
  std::cout << "End assembly" << std::endl;

  Profiler::startInterval("compress");
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();
  Profiler::stopInterval("compress");

  std::cout << "Solve linear system" << std::endl;
  la::LinearSolver solver(la::LinearSolver::CG, la::LinearSolver::BlockJacobi);
  solver.setTolerances(1e-10, 1e-12, PETSC_DEFAULT, 10000);
  solver.setOperators(A);
  solver.solve(rhs, x);
  solver.printConvergenceInfo();

  la::Vector residual_vec(dof_handler);
  A.vmult(x, residual_vec);
  residual_vec.add(-1.0, rhs);
  const double residual = residual_vec.norm();
  std::cout << "residual: " << residual << std::endl;

  la::Vector u_exact(dof_handler);
  la::LinearSolver solver_mass(
      la::LinearSolver::CG, la::LinearSolver::BlockJacobi);
  solver_mass.setTolerances(1e-12, 1e-14, PETSC_DEFAULT, 10000);
  solver_mass.setOperators(Mprj);
  solver_mass.solve(rhs_exact, u_exact);

  const ProbInfo info{
      .errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj),
      .errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA)};

  std::cout << "L2 Error (matrix-based): " << info.errL2 << std::endl;
  std::cout << "H1 Semi-error (matrix-based): " << info.errH1 << std::endl;

  std::cout << "Exporting solution..." << std::endl;
  if (mpi::root()) {
    std::filesystem::create_directories(cfg.output_path);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  const std::string stem = "lap_2d_mpi_p" + std::to_string(order) + "_" +
                           mesh_kind + "_nel" + std::to_string(nel);

  la::Vector u_error(x);
  u_error.add(-1.0, u_exact);

  geometry::MeshExporterSubmesh exporter(mesh, 10);
  exporter.attachVertexData(
      "u_h", postprocessing::projectSolutionSubmesh(
                 exporter, dof_handler, cell_manager, x));
  exporter.attachVertexData(
      "u_exact", postprocessing::projectSolutionSubmesh(
                     exporter, dof_handler, cell_manager, u_exact));
  exporter.attachVertexData(
      "u_error", postprocessing::projectSolutionSubmesh(
                     exporter, dof_handler, cell_manager, u_error));
  exporter.save(cfg.output_path + "/" + stem + ".pvtu");

  MPI_Barrier(MPI_COMM_WORLD);
  Profiler::stop("execution");
  if (mpi::root()) {
    Profiler::print();
  }

  return 0;
}
