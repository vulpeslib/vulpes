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

auto getPolyMeshes2D(
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  for (index_t nel : {8, 32, 128}) {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        base_path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

auto getPeriodicMeshes2D(
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  // read periodic mesh (with ghosts), then close topology to remove ghosts
  const geometry::Mesh2D<double, index_t> mesh =
      geometry::mesh2d::read<double, index_t>(
          base_path + "mesh/periodic_mesh_voronoi.vtu");
  geometry::Mesh2D<double, index_t> mesh_closed =
      geometry::mesh2d::closePeriodicTopology(mesh);
  meshes.push_back(mesh_closed);
  return meshes;
}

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

// ======== DIAGNOSTIC FUNCTIONS ========

struct MatrixDiagnostics {
  int estimated_rank;
  int null_space_dim;
  double condition_number;
  Eigen::JacobiSVD<Eigen::MatrixXd> svd;
};

MatrixDiagnostics analyzeMatrixRank(const Eigen::MatrixXd& A_full) {
  std::cout << "\n========== MATRIX DIAGNOSTICS ==========\n";
  
  // Compute SVD for rank and null space analysis
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A_full, Eigen::ComputeFullU | Eigen::ComputeFullV);
  const auto& singular_values = svd.singularValues();
  
  std::cout << "Matrix size: " << A_full.rows() << " x " << A_full.cols() << "\n";
  std::cout << "Singular values (all):\n";
  for (int i = 0; i < singular_values.size(); ++i) {
    std::cout << "  sigma[" << i << "] = " << singular_values(i) << "\n";
  }
  
  // Estimate rank based on tolerance
  const double tol = 1e-10 * singular_values(0);
  int estimated_rank = 0;
  for (int i = 0; i < singular_values.size(); ++i) {
    if (singular_values(i) > tol) {
      estimated_rank++;
    } else {
      break;
    }
  }
  
  double condition_number = singular_values(0) / singular_values(singular_values.size()-1);
  int null_space_dim = A_full.rows() - estimated_rank;
  
  std::cout << "\nRank estimation:\n";
  std::cout << "  Condition number: " << condition_number << "\n";
  std::cout << "  Estimated rank (tol=" << tol << "): " << estimated_rank << "\n";
  std::cout << "  Expected rank: " << A_full.rows() << "\n";
  std::cout << "  Null space dimension: " << null_space_dim << "\n";
  
  return {estimated_rank, null_space_dim, condition_number, std::move(svd)};
}

void analyzeNullSpace(const MatrixDiagnostics& diag) {
  if (diag.null_space_dim <= 0) {
    std::cout << "\nNo null space detected.\n";
    return;
  }
  
  const auto& singular_values = diag.svd.singularValues();
  const auto& V = diag.svd.matrixV();
  
  std::cout << "\nNull space vectors (first " << diag.null_space_dim 
            << " right singular vectors):\n";
  for (int ns = 0; ns < diag.null_space_dim; ++ns) {
    int sv_idx = V.rows() - 1 - ns;
    std::cout << "  Null space basis " << ns << " (from SV[" << sv_idx << "] = " 
              << singular_values(sv_idx) << "):\n";
    
    const auto& null_vec = V.col(sv_idx);
    
    // Check if it's approximately constant
    double mean = null_vec.mean();
    double max_dev = (null_vec.array() - mean).abs().maxCoeff();
    double variance = ((null_vec.array() - mean).pow(2)).mean();
    
    std::cout << "    Mean: " << mean << ", Max deviation from mean: " << max_dev 
              << ", Variance: " << variance << "\n";
    std::cout << "    First 10 components: ";
    for (int i = 0; i < std::min(10, (int)null_vec.size()); ++i) {
      std::cout << null_vec(i) << " ";
    }
    std::cout << "\n";
    
    // Check if constant within tolerance
    if (max_dev < 1e-8) {
      std::cout << "    --> CONSTANT VECTOR DETECTED (ill-posedness indicator)\n";
    }
  }
}

void checkRhsOrthogonality(const MatrixDiagnostics& diag, const la::Vector& rhs) {
  if (diag.null_space_dim <= 0) {
    std::cout << "\nNo null space, RHS orthogonality check not needed.\n";
    return;
  }
  
  std::cout << "\nRHS orthogonality to null space:\n";
  auto rhs_vec = rhs.toEigenMap();
  const auto& V = diag.svd.matrixV();
  
  for (int ns = 0; ns < diag.null_space_dim; ++ns) {
    int sv_idx = V.rows() - 1 - ns;
    const auto& null_vec = V.col(sv_idx);
    double dot_product = rhs_vec.dot(null_vec);
    std::cout << "  Null space basis " << ns << ": rhs^T * null_vec = " << dot_product << "\n";
    if (std::abs(dot_product) > 1e-6) {
      std::cout << "    --> INCONSISTENT: Problem has no solution!\n";
    }
  }
}

// ========================================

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

ProbInfo solveAndComputeError(const auto& mesh, std::size_t order) {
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

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  la::SparseMatrix A(dof_handler), dGA(dof_handler), Mprj(dof_handler);
  la::SparseMatrix IA(dof_handler), SA(dof_handler), IAn(dof_handler),
      SAn(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  const Eigen::Index ndof = fe_space.getBasis().size();
  const PetscInt total_dofs = dof_handler.ndofsGlobal();
  const PetscInt num_cells = mesh.numCells();

  // Print DOF information
  std::cout << "\n========== DOF Information ==========\n";
  std::cout << "Number of cells: " << num_cells << "\n";
  std::cout << "DOFs per cell (ndof): " << ndof << "\n";
  std::cout << "Expected total DOFs (cells x ndof): " << num_cells << " x "
            << ndof << " = " << num_cells * ndof << "\n";
  std::cout << "Actual total DOFs: " << total_dofs << "\n";
  std::cout << "\nCell-to-DOF mapping (first 5 cells):\n";
  for (index_t cell_id = 0; cell_id < std::min(5, static_cast<int>(num_cells));
       ++cell_id) {
    const auto cell_dofs = dof_handler.getCellToDof()[cell_id];
    std::cout << "  Cell " << cell_id << ": DOFs [";
    for (int j = 0; j < static_cast<int>(cell_dofs.size()); ++j) {
      std::cout << cell_dofs[j];
      if (j < static_cast<int>(cell_dofs.size()) - 1) {
        std::cout << ", ";
      }
    }
    std::cout << "]\n";
  }
  std::cout << "====================================\n\n";

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_smplx.integrate(cell_id);
    int_qfree.integrate(cell_id);
    const auto ii = dof_handler.getCellToDof()[cell_id].data();
    A.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    dGA.insertValues(int_qfree.getIntegral(&wf_stiff).data(), ii, ii, ndof);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass).data(), ii, ii, ndof);

    A.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    A.insertValues(
        int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    IA.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    IA.insertValues(
        int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof, la::RowMajor);
    SA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);

    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);
    rhs_exact.insertValues(
        int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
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
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id].data();
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof);
      A.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
          la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);
      dGA.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), ii, iin, ndof);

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

  IA.compress();
  SA.compress();
  IAn.compress();
  SAn.compress();
  
  // ====== PIN ONE DOF TO REMOVE NULL SPACE (PERIODIC ONLY) ======
  // For periodic problems, pin the constant mode of cell 0 to enforce 
  // zero mean constraint and remove the null space
  // This MUST be done AFTER compression because MatZeroRows requires assembled matrix
  if (geometry::mesh2d::isPeriodic(mesh)) {
    const PetscInt dof_to_pin = static_cast<PetscInt>(
        dof_handler.getCellToDof()[0][0]);
    std::cout << "Mesh is periodic - pinning DOF " << dof_to_pin 
              << " (constant mode of cell 0)\n";
    
    A.pinDof(dof_to_pin, 1.0);  // Set diagonal to 1.0, zero row and column
    rhs.setValue(dof_to_pin, 0.0);  // Set RHS entry to 0.0
    std::cout << "System modified (DOF pinned for periodicity)\n\n";
  }

  // Print assembled system information - matrix and RHS
  std::cout << "\n========== Assembled System ==========\n";
  std::cout << "RHS Vector (all terms):\n";
  PetscInt rhs_size = rhs.getSize();
  for (PetscInt i = 0; i < rhs_size; ++i) {
    std::cout << "  rhs[" << i << "] = " << rhs.getValue(i) << "\n";
  }

  std::cout << "\nMatrix A (top-left 10x10 block):\n";
  auto A_dense = A.toEigenDense();
  PetscInt block_size = std::min(10, static_cast<int>(A_dense.rows()));
  std::cout << A_dense.block(0, 0, block_size, block_size) << "\n";
  std::cout << "======================================\n\n";

  // ====== CALL MATRIX ILL-POSEDNESS DIAGNOSTICS ======
  Eigen::MatrixXd A_full = A_dense;
  MatrixDiagnostics diag = analyzeMatrixRank(A_full);
  analyzeNullSpace(diag);
  checkRhsOrthogonality(diag, rhs);
  std::cout << "=======================================\n\n";

  la::LinearSolver solver(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver.setOperators(A);
  solver.solve(rhs, x);

  la::Vector residual(dof_handler);
  A.vmult(x, residual);
  residual.add(-1.0, rhs);
  std::cout << "residual: " << residual.norm() << std::endl;

  la::Vector u_exact(dof_handler);

  // Risolve il sistema Mprj * u_exact = rhs_exact
  la::LinearSolver solver_mass(
      la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  solver_mass.setOperators(Mprj);

  // Solves Mprj * u_exact = rhs_exact
  solver_mass.solve(rhs_exact, u_exact);

  const auto errL2 = assemble::dg::computeError(dof_handler, x, u_exact, Mprj);
  const auto errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

  double h = 0;
  for (const auto& cell_ptr : cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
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

  std::cout << "order: " << order << std::endl;
  std::cout << "nlvls: " << nlvls << std::endl;
  std::cout << "mesh_kind: " << mesh_kind << std::endl;

  // Print the weak form structure
  std::cout << "\n========== WEAK FORM FORMULATION ==========" << std::endl;
  std::cout << "Problem: DG Method for Laplacian problem with Exact Solution"
            << std::endl;
  std::cout
      << "Domain: [0,1] x [0,1] with Dirichlet or periodic boundary conditions"
      << std::endl;
  std::cout << "Mesh: Polygonal cells (Voronoi or agglomerated)" << std::endl;
  std::cout << "FE Space: Discontinuous Galerkin with modal tensor-product "
               "Legendre basis on bounding box, order = "
            << order << std::endl;
  std::cout << "\nExact Solution: u(x,y) = sin(2*pi*x)*sin(2*pi*y)"
            << std::endl;
  std::cout << "Forcing Term: f(x,y) = 8*pi^2*sin(2*pi*x)*sin(2*pi*y)"
            << std::endl;
  std::cout << "\nBilinear Forms (A = A_cell + A_interior + A_symmetric):"
            << std::endl;
  std::cout << "  A_cell:      a_K(u,v) = int_{K} grad(u) dot grad(v) dx"
            << std::endl;
  std::cout
      << "  A_interior:  a_int(u,v) = int_{dK^-} (bc*grad(u) dot n_hat)*v ds "
         "(interior average)"
      << std::endl;
  std::cout << "  A_symmetric: a_sym(u,v) = gamma*int_{dK^-} u*v ds "
               "(penalty term)"
            << std::endl;
  std::cout << "    where gamma = 10*order (penalty parameter)" << std::endl;
  std::cout << "    and bc = -1 on boundary (no neighbor), -0.5 on interior "
               "(has neighbor)"
            << std::endl;
  std::cout << "\nNeighbor Coupling Terms:" << std::endl;
  std::cout
      << "  a_neigh_int: a_int_neigh(u,v) = 0.5*int_{e} (grad(u) dot n_hat)*v_"
         "neigh ds"
      << std::endl;
  std::cout << "  a_neigh_sym: a_sym_neigh(u,v) = -gamma*int_{e} u*v_neigh ds"
            << std::endl;
  std::cout << "    where e is the internal face" << std::endl;
  std::cout << "\nLinear Forms (L = L_volume + L_boundary):" << std::endl;
  std::cout << "  L_volume: l(v) = int_{K} f*v dx" << std::endl;
  std::cout << "  L_bound:  l_bound(v) = int_{dK^-} u_exact*(gamma*v - grad(v)"
               " dot n_hat) ds (Dirichlet BC enforcement)"
            << std::endl;
  std::cout << "\nFinal Discrete Problem:" << std::endl;
  std::cout << "  Find u_h in V_h such that:" << std::endl;
  std::cout << "  A(u_h, v_h) = L(v_h)  for all v_h in V_h" << std::endl;
  std::cout << "========================================\n" << std::endl;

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
      return getPeriodicMeshes2D();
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
    const auto info = solveAndComputeError(meshes[i], order);

    L2_errors[i] = info.errL2;
    DG_errors[i] = info.errH1;
    h_vec[i] = info.h;

    std::cout << "Mesh diameter: " << h_vec[i] << std::endl;
    std::cout << "L2 Error for mesh number " << i + 1 << ": " << L2_errors[i]
              << std::endl;
    std::cout << "DG Error for mesh number " << i + 1 << ": " << DG_errors[i]
              << std::endl;
  }

  const auto L2_conv_orders = postprocessing::computeOrder(L2_errors, h_vec);
  const auto DG_conv_orders = postprocessing::computeOrder(DG_errors, h_vec);
  std::cout << "L2 convergence orders: " << L2_conv_orders << std::endl;
  std::cout << "DG convergence orders: " << DG_conv_orders << std::endl;

  return 0;
}
