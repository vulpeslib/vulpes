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

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

#include <vulpes/geometry/agglomeration/gnn_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/kmeans_agglomeration.hpp>
#include <vulpes/geometry/agglomeration/parmetis_agglomeration.hpp>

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
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/profiler.hpp"

constexpr std::size_t dim = 2;
using index_t = int32_t;
using namespace vulpes;

// Pre-saved hierarchical polygonal meshes
auto getPolyMeshes2D(
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  for (index_t nel : {8, 32, 128}) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

// Pre-saved hierarchical polygonal meshes with periodic BCs
auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  // Cap n_lvls at 8 to avoid requesting non-existent mesh files
  if (n_lvls > 8) {
    n_lvls = 8;
  }
  // read periodic meshes
  if (n_lvls > 0) {
  for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
        "_voronoi.vtu"));
  }
  }
  else
  { // A debugging almost squared mesh
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
      "/workspaces/vulpes/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

// Cartesian meshes generated with polymesher
template <std::size_t Dim>
auto getCartesianMeshes(index_t n_lvls) {
  using MeshType = std::conditional_t<
      Dim == 2, geometry::Mesh2D<double, index_t>,
      std::conditional_t<Dim == 3, geometry::Mesh3D<double, index_t>, void>>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    if constexpr (Dim == 2) {
      meshes.push_back(geometry::mesh2d::rectangle<double, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, true));
    } else if constexpr (Dim == 3) {
      meshes.push_back(geometry::mesh3d::rect_cuboid<double, index_t>(
          {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, false));
    }
    n = std::round(double(n) * std::pow(2.0, 1.0 / Dim));
  }
  return meshes;
}

auto getKWayMeshes(index_t n_lvls, const std::string& agg_type) {
  using MeshType = geometry::Mesh2D<double, index_t>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  geometry::KMeansAgglomeration<MeshType> kmeans(
      geometry::KMeansAlgType::Base, 1000, 1e-4);
  geometry::ParmetisAgglomeration<MeshType> parmetis_agg;
  const auto tmp = geometry::mesh2d::rectangle<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);

  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    const auto mesh_agg =
        agg_type == "kway_kmeans"
            ? kmeans.agglomerate(
                  tmp, geometry::MethodType::DirectKWay, n * n)[0]
            : parmetis_agg.agglomerate(
                  tmp, geometry::MethodType::DirectKWay, n * n)[0];
    meshes.push_back(mesh_agg);

    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  return meshes;
}

auto getBisectMeshes(index_t n_lvls, const std::string& agg_type) {
  using MeshType = geometry::Mesh2D<double, index_t>;
  std::vector<MeshType> meshes;
  const auto tmp = geometry::mesh2d::rectangle<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {1024, 1024}, true);

  if (agg_type == "bisect_kmeans") {
    geometry::KMeansAgglomeration<MeshType> kmeans(
        geometry::KMeansAlgType::Base, 1000, 1e-4);
    return kmeans.agglomerate(tmp, geometry::MethodType::BisectNRef, n_lvls);
  }

  if (agg_type == "bisect_metis") {
    geometry::ParmetisAgglomeration<MeshType> parmetis_agg;
    return parmetis_agg.agglomerate(
        tmp, geometry::MethodType::BisectNRef, n_lvls);
  }

  if (agg_type == "bisect_gnn") {
    const std::string model_dir =
        "/workspaces/vulpes/vulpes/geometry/gnn_models/";
    geometry::GNNAgglomeration<MeshType> gnn_agg(
        model_dir, geometry::SAGEType::Base);
    return gnn_agg.agglomerate(
        tmp, geometry::MethodType::BisectNRef, n_lvls, true);
  }

  std::cout << "ERROR: unknown 'agg_type'" << std::endl;
  std::exit(-1);
}

struct ProbInfo {
  double errL2;
  double errH1;
  double h;
};

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  tria             : structured cartesian meshes \n"
            << "  poly_meshes      : polygonal meshes from mesh/Mesh_P_*.vtk\n"
            << "  kway_kmeans      : agglomerated via k-means (direct k-way)\n"
            << "  kway_metis       : agglomerated via ParMETIS (direct k-way)\n"
            << "  bisect_metis     : ParMETIS bisect refinement sequence\n"
            << "  bisect_kmeans    : k-means bisect refinement sequence\n"
            << "  bisect_gnn       : GNN-based bisect refinement sequence\n"
            << "  periodic_meshes  : periodic Voronoi mesh in mesh/periodic/\n"
            << std::endl;
}

ProbInfo solveAndComputeError(
    const auto& mesh,
    std::size_t order,
    const std::string& mesh_kind,
    std::size_t mesh_index = 0) {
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

  // Weak forms (assembled later by the integrators):
  // a_K(u,v)   = int_K grad(u) dot grad(v) dx
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  // m_K(u,v)   = int_K u v dx
  auto wf_mass = u * v;
  // l_K(v)     = int_K f v dx
  auto wf_F = force * v;
  // a_IA(u,v)  = int_dK bc (grad(u) dot n) v ds
  // IA  = interior (average) term on the same cell block (a_IA)
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  // a_SA(u,v)  = int_dK gamma u v ds
  // SA  = symmetric/penalty term on the same cell block (a_SA)
  auto wf_SA = gamma * u * v;
  // a_IAn(u,v) = int_e 0.5 (grad(u) dot n) v_neigh ds
  // IAn = interior (average) term coupling to neighbor (a_IAn)
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  // a_SAn(u,v) = - int_e gamma u v_neigh ds
  // SAn = symmetric/penalty term coupling to neighbor (a_SAn)
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  // l_bnd(v)   = int_dK u_exact (gamma v - grad(v) dot n) ds
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  // l_ex(v)    = int_K u_exact v dx
  auto wf_rhs_exact = u_exact_expr * v;

  // l_const(v) = int_K 1 * v dx
  // Used to compute spatial averages and project constant functions.
  // Required when there is a non-trivial kernel (e.g., periodic BCs, Neumann)
  fe::FeExpressionConstant<dim> const_one(1.0);
  auto wf_rhs_const = const_one * v;

  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // STEP 1: Set up integrators for volume and face contributions.
  // - int_smplx: simplexified integration for volume + boundary terms.
  // - int_qfree: quadrature-free integration for volume + interior face terms.
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact, &wf_rhs_const),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

      la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
      la::SparseMatrix IA(dof_handler), SA(dof_handler), IAn(dof_handler),
        SAn(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler), rhs_const(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();

    for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // STEP 2: Integrate all weak-form terms on the current cell.
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);

    // STEP 3: Map local DOFs (cell-based DG) to global indices.
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    // STEP 4: Assemble volume stiffness and mass terms (cell-local block).
    A.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);

    // STEP 5: Assemble interior face terms that stay on the cell block.
    A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(
      int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // STEP 6: Store split matrices for diagnostics/post-processing.
    IA.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    IA.insertValues(
      int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof, la::RowMajor);
    SA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // STEP 7: Assemble RHS volume load and Dirichlet boundary contribution.
    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);

    // Reference solution and constant projection RHSs
    rhs_exact.insertValues(
        int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
    rhs_const.insertValues(
        int_smplx.getIntegral(&wf_rhs_const).data(), ii, ndof);

    // Boundary contribution
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    const auto check = [&](auto wf, index_t nid = 0) {
      const double err =
          (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf, nid))
              .cwiseAbs()
              .maxCoeff();
      if (err > 1e-8) {
        std::cout << "err: " << err << std::endl;
        std::cout << "WARNING: large error" << std::endl;
      }
    };
    check(&wf_stiff);
    check(&wf_mass);
    check(&wf_IA);
    check(&wf_SA);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      // STEP 8: Assemble neighbor coupling blocks across each face.
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      A.insertValues(
        int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
        la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);
      dGA.insertValues(
        int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

      // STEP 9: Store split neighbor contributions for diagnostics.
      IAn.insertValues(
        int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      IAn.insertValues(
        int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
        la::RowMajor);
      SAn.insertValues(
        int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

      check(&wf_IAn, ni);
      check(&wf_SAn, ni);
    }
  }

  // Compress all matrices after assembly
  A.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();
  rhs_const.compress();

  IA.compress();
  SA.compress();
  IAn.compress();
  SAn.compress();

  // ====== PIN ONE DOF TO REMOVE NULL SPACE (PERIODIC ONLY) ======
  // For periodic problems, pin the constant mode of cell 0 to enforce
  // zero mean constraint and remove the null space
  // This MUST be done AFTER compression because MatZeroRows requires assembled
  // matrix
  if (geometry::mesh2d::isPeriodic(mesh)) {
    const PetscInt dof_to_pin =
        static_cast<PetscInt>(dof_handler.getCellToDof()[0][0]);
    std::cout << "Mesh is periodic - pinning DOF " << dof_to_pin
              << " (constant mode of cell 0)\n";

    A.pinDof(dof_to_pin, 1.0);      // Set diagonal to 1.0, zero row and column
    rhs.setValue(dof_to_pin, 0.0);  // Set RHS entry to 0.0
    std::cout << "System modified (DOF pinned for periodicity)\n\n";
  }

  // Solve the linear system with PETSC
  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, x);

  // Residual check
  la::Vector residual(dof_handler);
  A.vmult(x, residual);
  residual.add(-1.0, rhs);
  std::cout << "residual: " << residual.norm() << std::endl;

  // Compute exact solution vector
  la::Vector u_exact(dof_handler);

  // Solve the system Mprj * u_exact = rhs_exact
  la::LinearSolver solver_mass(
      la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver_mass.setOperators(Mprj);

  // Solves Mprj * u_exact = rhs_exact
  solver_mass.solve(rhs_exact, u_exact);

  // ====== ENFORCE SAME AVERAGE IN PHYSICAL SPACE (PERIODIC ONLY) ======
  // For periodic problems, the solution is defined up to an arbitrary constant.
  // Here we enforce that the numerical solution has the same average as the
  // exact solution to remove this arbitrary constant.
  if (geometry::mesh2d::isPeriodic(mesh)) {
    double domain_measure = 0.0;
    for (const auto& cell_ptr : cell_manager.getCells()) {
      domain_measure += cell_ptr->measure();
    }
    assemble::dg::forceIgualMean(dof_handler, x, u_exact, Mprj, rhs_const,
                                  domain_measure);
  }

  const auto errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
  const auto errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  // Export Solution
  {
    std::cout << "Exporting solution..." << std::endl;
    std::filesystem::create_directories("output_vtk");

    // Compute pointwise error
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
    exporter.save(
        "output_vtk/Laplacian_DG_2D_P" + std::to_string(order) + "_" +
        mesh_kind + "_" + std::to_string(mesh_index) + ".vtu");
  }

  return ProbInfo{.errL2 = errL2, .errH1 = errH1, .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc < 4) {
    std::cout << "ERRROR: you must pass order, #lvls, mesh kind" << std::endl;
    printMeshKindOptions();
    return -1;
  }

  const index_t order = std::atoi(argv[1]);
  const index_t nlvls = std::atoi(argv[2]);
  const std::string mesh_kind(argv[3]);
  std::cout << "Selected parameters " << std::endl;
  std::cout << "order: " << order << std::endl;
  std::cout << "nlvls: " << nlvls << std::endl;
  std::cout << "mesh_kind: " << mesh_kind << std::endl;

  // ========================================================================
  // MATHEMATICAL PROBLEM FORMULATION
  // ========================================================================
  //
  // STRONG FORM: Poisson Equation with Manufactured Solution
  // ---------------------------------------------------------
  // Find u : Omega -> R such that:
  //
  //   -Delta u = f           in Omega = [0,1] x [0,1]
  //       u = g_D            on Gamma_D (Dirichlet boundary)
  //       u(x+L) = u(x)      (Periodic boundary conditions)
  //
  // where Delta = d^2/dx^2 + d^2/dy^2 is the Laplacian operator.
  //
  // MANUFACTURED SOLUTION (Method of Manufactured Solutions):
  // ----------------------------------------------------------
  // Exact solution:  u(x,y) = sin(2*pi*x) * sin(2*pi*y)
  // Forcing term:    f(x,y) = 8*pi^2 * sin(2*pi*x) * sin(2*pi*y)
  //
  // Verification: -Delta u = -(-4*pi^2 * sin(2*pi*x) * sin(2*pi*y)
  //                           -4*pi^2 * sin(2*pi*x) * sin(2*pi*y))
  //                        = 8*pi^2 * sin(2*pi*x) * sin(2*pi*y) = f(x,y)
  //
  // DISCONTINUOUS GALERKIN DISCRETIZATION
  // --------------------------------------
  // Finite Element Space: V_h = {v in L^2(Omega) : v|_K in P^p(K) for all K}
  //   - Discontinuous across element interfaces
  //   - Modal Legendre basis on element bounding boxes
  //   - Polynomial order p (user-defined)
  //
  // SYMMETRIC INTERIOR PENALTY (SIP-DG) WEAK FORMULATION:
  // ------------------------------------------------------
  // Find u_h in V_h such that for all v_h in V_h:
  //
  //   A(u_h, v_h) = L(v_h)
  //
  // where the bilinear form A(.,.) consists of:
  //
  // 1. Volume integral (cell contribution):
  //    a_K(u,v) = sum_K int_K grad(u) . grad(v) dx
  //
  // 2. Interior face terms (coupling between elements):
  //    - Average term:  -int_e {{grad(u).n}} [v] ds
  //                     -int_e {{grad(v).n}} [u] ds
  //    - Penalty term:  +int_e (sigma/h_e) [u] [v] ds
  //
  //    where {{.}} = average, [.] = jump across interface e
  //          sigma = 10*p^2 (penalty parameter)
  //          h_e = face diameter
  //
  // 3. Boundary terms (Dirichlet BC enforcement):
  //    - Consistency:  -int_{Gamma_D} (grad(u).n) v ds
  //    - Symmetry:     -int_{Gamma_D} (grad(v).n) (u - g_D) ds
  //    - Penalty:      +int_{Gamma_D} (sigma/h) (u - g_D) v ds
  //
  // Linear form L(v):
  //    L(v) = int_Omega f * v dx
  //           + boundary terms with g_D
  //
  // PERIODIC BOUNDARY CONDITIONS:
  // ------------------------------
  // For periodic problems, the constant mode is in the null space:
  //   - Pin one DOF (constant mode of first cell) to remove null space
  //   - After solving, enforce that avg(u_h) = avg(u_exact)
  //
  // ERROR MEASURES:
  // ---------------
  // L^2 error:  ||u - u_h||_{L^2} = sqrt(int_Omega (u - u_h)^2 dx)
  // H^1 error:  ||u - u_h||_{H^1} = sqrt(int_Omega |grad(u - u_h)|^2 dx)
  //
  // IMPLEMENTATION NOTES:
  // ---------------------
  // - Integrators: Simplexify (boundary) + QFree (volume)
  // - Mesh types: Cartesian, Voronoi, agglomerated
  // - Solver: Direct LU factorization via PETSc
  // ========================================================================

  const auto get_meshes = [&]() {
    if (mesh_kind == "tria") {
      return getCartesianMeshes<dim>(nlvls);
    } else if (mesh_kind == "poly_meshes") {
      return getPolyMeshes2D();
    } else if (mesh_kind == "kway_kmeans") {
      return getKWayMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "kway_metis") {
      return getKWayMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "bisect_metis") {
      return getBisectMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "bisect_kmeans") {
      return getBisectMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "bisect_gnn") {
      return getBisectMeshes(nlvls, mesh_kind);
    } else if (mesh_kind == "periodic_meshes") {
      return getPeriodicMeshes2D(nlvls);
    } else {
      std::cout << "ERROR: unknown mesh kind" << std::endl;
      printMeshKindOptions();
      std::exit(-1);
    }
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  std::cout << "Solving with P" << order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order, mesh_kind, i);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    std::cout << "Mesh diameter: " << h_vec[i] << std::endl;
    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  if (meshes.size() > 1) {
    const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
    const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
    std::cout << "L2 convergence orders: " << L2_conv_orders << std::endl;
    std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;
  }

  return 0;
}
