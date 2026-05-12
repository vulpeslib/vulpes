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

// Author: Emanuele Caruso <emanuele1.caruso@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

// ========== WEAK FORM FORMULATION ==========
// Problem: DG Method for Laplacian problem with Exact Solution
// Domain: [0,1] x [0,1] with Dirichlet or periodic boundary conditions
// Mesh: Polygonal cells (Voronoi or agglomerated)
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
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  index_t nel = 8;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
    nel *= 2;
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
  } else {  // A debugging almost squared mesh
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        "/workspaces/vulpes/examples/data/"
        "mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

auto getRectanglePeriodicMeshes2D(index_t n_lvls, bool tria_elements) {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;

  // Debug/default run: single lightweight 3x3 mesh.
  if (n_lvls <= 0) {
    meshes.push_back(geometry::mesh2d::rectangle_periodic<double, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {3, 3}, tria_elements));
    return meshes;
  }

  // Convergence-oriented structured sequence: n = 2^(2+i), i = 0..n_lvls.
  for (index_t i = 0; i <= n_lvls; ++i) {
    const index_t n = static_cast<index_t>(1) << (2 + i);
    meshes.push_back(geometry::mesh2d::rectangle_periodic<double, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria_elements));
  }

  return meshes;
}

// Cartesian meshes (square/rectangular in 2D or 3D) with
// uniform refinement levels
// Accepts triangular elements of squared elements in 2D
// (tria_elements = true) or squared elements (tria_elements = false)
template <std::size_t Dim>
auto getCartesianMeshes(index_t n_lvls, bool tria_elements) {
  using MeshType = std::conditional_t<
      Dim == 2, geometry::Mesh2D<double, index_t>,
      std::conditional_t<Dim == 3, geometry::Mesh3D<double, index_t>, void>>;
  std::vector<MeshType> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    if constexpr (Dim == 2) {
      meshes.push_back(geometry::mesh2d::rectangle<double, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria_elements));
    } else if constexpr (Dim == 3) {
      meshes.push_back(geometry::mesh3d::rect_cuboid<double, index_t>(
          {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}));
    }
    n = std::round(double(n) * std::pow(2.0, 1.0 / Dim));
  }
  return meshes;
}

// Agglomerated meshes via direct k-way partitioning (non-hierarchical)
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
  double errL2int;
  double errH1int;
  double errJump;
  double errDG;
  double h;
};

void printMeshKindOptions() {
  std::cout
      << "Available mesh kinds:\n"
      << "  tria             : structured cartesian meshes with triangular "
         "elements\n"
      << "  sqr              : structured cartesian meshes with square "
         "elements\n"
      << "  poly_meshes      : polygonal meshes from mesh/Mesh_P_*.vtk\n"
      << "  kway_kmeans      : agglomerated via k-means (direct k-way)\n"
      << "  kway_metis       : agglomerated via ParMETIS (direct k-way)\n"
      << "  bisect_metis     : ParMETIS bisect refinement sequence\n"
      << "  bisect_kmeans    : k-means bisect refinement sequence\n"
      << "  bisect_gnn       : GNN-based bisect refinement sequence\n"
      << "  rect_tri_periodic: periodic rectangular mesh with triangle "
         "elements \n"
      << "  rect_sq_periodic : periodic rectangular mesh with square elements "
         "\n"
      << "  voronoi_periodic : periodic Voronoi meshes in mesh/periodic/\n"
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

  fe::FeExpressionFunctionWrapper<dim, dim> grad_u_exact_expr(
      [](const Eigen::Vector2d& pt) -> Eigen::Vector2d {
        return {
            2 * M_PI * std::cos(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]),
            2 * M_PI * std::sin(2 * M_PI * pt[0]) * std::cos(2 * M_PI * pt[1])};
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
  // bc=-0.5 if interior and -1 if boundary (no neighbor)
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
  // l_ex(v)    = int_K u_exact v dx (used to calculate errors)
  auto wf_rhs_exact = u_exact_expr * v;

  // l_const(v) = int_K 1 * v dx
  // Used to compute spatial averages and project constant functions.
  // Required when there is a non-trivial kernel (e.g., periodic BCs, Neumann)
  fe::FeExpressionConstant<dim> const_one(1.0);
  auto wf_rhs_const = const_one * v;

  // These are the main managing tools to handle the assembly of
  //  volume and face integrals on the polygonal mesh.
  assemble::CellManager cell_manager(mesh, fe_space);
  dofs::DofHandler dof_handler(mesh);
  dof_handler.distributeDofs(fe_space);

  // Set up integrators for volume and face contributions.
  // - int_smplx: simplexified integration for volume + boundary terms.
  // - int_qfree: quadrature-free integration for volume + interior face terms.
  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager,
      std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact, &wf_rhs_const),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  // assemble::WeakFormIntegratorQFree int_qfree(
  //    mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
  //    std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  la::SparseMatrix A(dof_handler), K(dof_handler), dGA(dof_handler),
      S(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler),
      rhs_const(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    // Integrate all weak-form terms on the current cell.
    int_smplx.integrate(cell_id);
    // int_qfree.integrate(cell_id);

    // Map local DOFs (cell-based DG) to global indices.
    const auto ii = dof_handler.getCellToDof()[cell_id].data();

    // Assemble volume stiffness and mass terms (cell-local block).
    // A.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    A.insertValues(int_smplx.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    K.insertValues(int_smplx.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    // dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    dGA.insertValues(int_smplx.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    // Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);
    Mprj.insertValues(int_smplx.getIntegral(&wf_mass).data(), ii, ii, ndof);

    // Assemble interior face terms that stay on the cell block.
    // A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof);
    // A.insertValues(
    //    int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);

    // Add transpose of IA (symmetry of interior average term)
    A.insertValues(
        int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);

    // dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    dGA.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);
    // A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);
    S.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // Assemble RHS volume load and Dirichlet boundary contribution.
    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);

    // Reference solution and constant projection RHSs
    //  (for error computation and non trivial kernel purposes)
    rhs_exact.insertValues(
        int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
    rhs_const.insertValues(
        int_smplx.getIntegral(&wf_rhs_const).data(), ii, ndof);

    // Boundary contribution
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    // Validation: compare simplexified vs quadrature-free integrals.
    // Both methods should produce similar results for the
    // same integral. If difference exceeds 1e-8 threshold,
    // warns of potential integration issues.
    // const auto check = [&](auto wf, index_t nid = 0) {
    //  const double err =
    //      (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf, nid))
    //          .cwiseAbs()
    //          .maxCoeff();
    //   if (err > 1e-8) {
    //     std::cout << "err: " << err << std::endl;
    //     std::cout << "WARNING: large integration error in "
    //               << "assembly!!" << std::endl;
    //  }
    //};
    // check(&wf_stiff);
    // check(&wf_mass);
    // check(&wf_IA);
    // check(&wf_SA);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      // Assemble neighbor coupling blocks across each face.
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof);
      // Add transpose
      A.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof,
          la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
      S.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
      dGA.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
    }
  }

  // Compress all matrices after assembly
  A.compress();
  K.compress();
  S.compress();
  dGA.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();
  rhs_const.compress();

  // ====== PIN ONE DOF TO REMOVE NULL SPACE (PERIODIC ONLY) ======
  // For periodic problems, pin the constant mode of cell 0 to enforce
  // zero mean constraint and remove the null space
  if (geometry::mesh2d::isPeriodic(mesh)) {
    const PetscInt dof_to_pin =
        static_cast<PetscInt>(dof_handler.getCellToDof()[0][0]);
    std::cout << "Mesh is periodic - pinning DOF " << dof_to_pin
              << " (constant mode of cell 0)\n";

    A.pinDof(dof_to_pin, 1.0);      // Set diagonal to 1.0, zero row and column
    rhs.setValue(dof_to_pin, 0.0);  // Set RHS entry to 0.0
    rhs.compress();                 // Re-assemble RHS after modification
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

  // Integration tests are in test/serial/assemble/test_assemble_laplacian.cpp

  // Exact solution vector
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
    assemble::dg::forceEqualMean(
        dof_handler, x, u_exact, Mprj, rhs_const, domain_measure);
  }

  const auto errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
  const auto errL2int = assemble::dg::computeL2Error(
      mesh, cell_manager, dof_handler, x, u_exact_expr);
  const auto errH1int = assemble::dg::computeH1SemiError(
      mesh, cell_manager, dof_handler, x, grad_u_exact_expr);
  // valid only for HOMOG. Dirichlet BCs, otherwise needs to be modified to
  // include boundary contributions
  const auto errJump = assemble::dg::computeJumpError(dof_handler, x, S);
  const auto errDG = assemble::dg::computeDGError(errH1int, errJump);
 
  std::cout << "\nL2 Error (matrix-based): " << errL2 << "\n";
  std::cout << "L2 Error (integration-based): " << errL2int << "\n\n";
  std::cout << "H1 Semi-error (integration-based): " << errH1int << "\n";
  std::cout << "Jump error: " << errJump << "\n";
  std::cout << "Combined DG error: " << errDG << "\n";

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  // Export Solution to VTK files
  {
    std::cout << "Exporting solution..." << std::endl;
    std::filesystem::create_directories("output_vtk");

    // Export mesh only (for post-processing)
    geometry::MeshExporter mesh_exporter(mesh);
    mesh_exporter.save(
        "output_vtk/Laplacian_DG_2D_Mesh_" + mesh_kind + "_" +
        std::to_string(mesh_index) + ".vtu");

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

  return ProbInfo{
      .errL2 = errL2,
      .errL2int = errL2int,
      .errH1int = errH1int,
      .errJump = errJump,
      .errDG = errDG,
      .h = h};
}

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc < 4) {
    std::cout << "ERROR: you must pass order, #lvls, mesh kind" << std::endl;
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

  const auto get_meshes = [&]() {
    if (mesh_kind == "tria") {
      return getCartesianMeshes<dim>(nlvls, true);
    } else if (mesh_kind == "sqr") {
      return getCartesianMeshes<dim>(nlvls, false);
    } else if (mesh_kind == "poly_meshes") {
      return getPolyMeshes2D(nlvls);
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
    } else if (mesh_kind == "rect_tri_periodic") {
      return getRectanglePeriodicMeshes2D(nlvls, true);
    } else if (mesh_kind == "rect_sq_periodic") {
      return getRectanglePeriodicMeshes2D(nlvls, false);
    } else if (mesh_kind == "voronoi_periodic") {
      return getPeriodicMeshes2D(nlvls);
    } else {
      std::cout << "ERROR: unknown mesh kind" << std::endl;
      printMeshKindOptions();
      std::exit(-1);
    }
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_errors_int(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  std::cout << "Solving with P" << order << std::endl;
  std::cout << std::endl;

  for (std::size_t i = 0; i < meshes.size(); i++) {
    const auto info = solveAndComputeError(meshes[i], order, mesh_kind, i);

    L2_errors[i] = info.errL2;
    L2_errors_int[i] = info.errL2int;
    DG_errors[i] = info.errDG;
    h_vec[i] = info.h;

    std::cout << "Mesh diameter: " << h_vec[i] << std::endl;
    std::cout << "L2 Error (matrix) for mesh number " << i + 1 << ": "
              << L2_errors[i] << std::endl;
    std::cout << "L2 Error (integration) for mesh number " << i + 1 << ": "
              << L2_errors_int[i] << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  if (meshes.size() > 1) {
    const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
    const auto L2_conv_orders_int =
        postprocessing::computeOrder(L2_errors_int, h_vec);
    const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
    std::cout << "L2 convergence orders (matrix): " << L2_conv_orders
              << std::endl;
    std::cout << "L2 convergence orders (integration): " << L2_conv_orders_int
              << std::endl;
    std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;
  }

  return 0;
}
