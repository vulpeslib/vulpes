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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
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
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"

namespace vulpes {

constexpr std::size_t dim = 2;
using index_t = int32_t;

enum class AnalyticalCheckStatus {
  Pass,
  Fail,
  NotImplemented,
};

constexpr std::size_t k_num_analytical_checks = 10;

struct AnalyticalCheckSummary {
  std::array<
      std::pair<const char*, AnalyticalCheckStatus>,
      k_num_analytical_checks>
      entries{};
  std::size_t pass_count = 0;
  std::size_t fail_count = 0;
  std::size_t not_impl_count = 0;
};

struct ProbInfo {
  double errL2;
  double errL2int;
  double errH1;
  double h;
  AnalyticalCheckSummary analytical_summary;
};

const char* analyticalCheckStatusToString(AnalyticalCheckStatus status) {
  switch (status) {
    case AnalyticalCheckStatus::Pass:
      return "PASS";
    case AnalyticalCheckStatus::Fail:
      return "FAIL";
    case AnalyticalCheckStatus::NotImplemented:
      return "NOT IMPLEMENTED";
  }
  return "UNKNOWN";
}

void printAnalyticalCheckSummaryAligned(const AnalyticalCheckSummary& summary) {
  constexpr int label_width = 38;
  constexpr int status_width = 16;

  std::cout << "\n=== Analytical Check Summary ===" << std::endl;
  std::cout << std::left << std::setw(label_width) << "Check" << std::left
            << std::setw(status_width) << "Status" << std::right
            << std::setw(14) << "Count" << std::endl;
  std::cout << std::string(label_width + status_width + 14, '-') << std::endl;

  for (const auto& [label, status] : summary.entries) {
    std::cout << std::left << std::setw(label_width) << label << std::left
              << std::setw(status_width)
              << analyticalCheckStatusToString(status) << std::right
              << std::setw(14) << 1 << std::endl;
  }

  std::cout << std::string(label_width + status_width + 14, '-') << std::endl;
  std::cout << std::left << std::setw(label_width) << "Totals" << std::left
            << std::setw(status_width) << "PASS" << std::right << std::setw(14)
            << summary.pass_count << std::endl;
  std::cout << std::left << std::setw(label_width) << "" << std::left
            << std::setw(status_width) << "FAIL" << std::right << std::setw(14)
            << summary.fail_count << std::endl;
  std::cout << std::left << std::setw(label_width) << "" << std::left
            << std::setw(status_width) << "NOT IMPLEMENTED" << std::right
            << std::setw(14) << summary.not_impl_count << std::endl;
}

void printDenseMatrixForValidation(
    const std::string& name, const la::SparseMatrix& M) {
  const auto M_dense = M.toEigenDense();
  const Eigen::Index n_show = std::min<Eigen::Index>(6, M_dense.rows());
  std::cout << "\n" << name << " (dense) =" << std::endl;
  std::cout << std::fixed << std::setprecision(4);
  for (Eigen::Index i = 0; i < n_show; ++i) {
    for (Eigen::Index j = 0; j < n_show; ++j) {
      std::cout << std::setw(10) << M_dense(i, j);
    }
    std::cout << std::endl;
  }
  if (M_dense.rows() > n_show || M_dense.cols() > n_show) {
    std::cout << "  ... showing top-left " << n_show << "x" << n_show
              << " block only" << std::endl;
  }
}

void printDenseVectorForValidation(
    const std::string& name, const la::Vector& v) {
  const auto v_eigen = v.toEigenMap();
  const Eigen::Index n_show = std::min<Eigen::Index>(6, v_eigen.size());
  std::cout << "\n" << name << " = [" << std::endl;
  std::cout << std::fixed << std::setprecision(4);
  for (Eigen::Index i = 0; i < n_show; ++i) {
    std::cout << "  " << std::setw(10) << v_eigen(i)
              << (i + 1 == n_show ? "" : ",") << std::endl;
  }
  if (v_eigen.size() > n_show) {
    std::cout << "  ... showing first " << n_show << " entries only"
              << std::endl;
  }
  std::cout << "]" << std::endl;
}

void printDenseEigenMatrixForValidation(
    const std::string& name, const Eigen::MatrixXd& M) {
  const Eigen::Index n_show = std::min<Eigen::Index>(6, M.rows());
  std::cout << "\n" << name << " (dense) =" << std::endl;
  std::cout << std::fixed << std::setprecision(4);
  for (Eigen::Index i = 0; i < n_show; ++i) {
    for (Eigen::Index j = 0; j < n_show; ++j) {
      std::cout << std::setw(10) << M(i, j);
    }
    std::cout << std::endl;
  }
  if (M.rows() > n_show || M.cols() > n_show) {
    std::cout << "  ... showing top-left " << n_show << "x" << n_show
              << " block only" << std::endl;
  }
}

struct AnalyticalExpectedMatricesForDebug {
  // Availability flags indicate whether the analytical expression has been
  // implemented for that matrix in the current debug workflow.
  bool has_K = false;
  bool has_M = false;
  bool has_IA = false;
  bool has_SA = false;
  bool has_IAn = false;
  bool has_SAn = false;
  bool has_dGA = false;
  bool has_A = false;

  Eigen::MatrixXd K;
  Eigen::MatrixXd M;
  Eigen::MatrixXd IA;
  Eigen::MatrixXd SA;
  Eigen::MatrixXd IAn;
  Eigen::MatrixXd SAn;
  Eigen::MatrixXd dGA;
  Eigen::MatrixXd A;
};

AnalyticalExpectedMatricesForDebug computeAnalyticalExpectedMatricesForDebug(
    const auto& mesh,
    const auto& dof_handler,
    std::size_t order,
    const std::string& mesh_kind) {
  const auto ndof_global = dof_handler.ndofsGlobal();
  AnalyticalExpectedMatricesForDebug expected;

  // Initialize all analytical matrices with zero size-compatible containers.
  // Individual matrices are later marked as available when implemented.
  expected.K = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.M = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.IA = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.SA = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.IAn = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.SAn = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.dGA = Eigen::MatrixXd::Zero(ndof_global, ndof_global);
  expected.A = Eigen::MatrixXd::Zero(ndof_global, ndof_global);

  // K analytical expression currently implemented only for:
  // 2x2 Cartesian square grid, order=1 (3 modal DOFs per cell).
  const bool is_k_target_case =
      mesh_kind == "sqr" && mesh.numCells() == 4 && order == 1;
  const bool has_expected_layout =
      ndof_global == 12 && dof_handler.getCellToDof()[0].size() == 3;

  if (is_k_target_case && has_expected_layout) {
    // For P1 modal basis on each square cell, the local volume stiffness is:
    //   K_loc = int_K grad(phi_i) dot grad(phi_j) dx = diag(0, 3, 3)
    // Why:
    // With FeSpaceModalLegendreDQ<2> order=1, basis functions on [-1,1]^2 are:
    //   phi0 = 1/2, phi1 = (sqrt(3)/2) * x, phi2 = (sqrt(3)/2) * y
    // - phi_0 is constant => grad(phi_0)=0, so first row/column are zero.
    // - grad(phi_1) and grad(phi_2) are orthogonal directions (x/y), so
    //   cross terms vanish grad(phi_i) dot grad(phi_j) = 0 for i!=j.
    // - grad(phi_1) dot grad(phi_1) = grad(phi_2) dot grad(phi_2)
    //   = (sqrt(3)/2)*(sqrt(3)/2) = 3/4, which integrated on the cell [-1,1]^2
    //   gives 4*3/4 = 3.
    const Eigen::Matrix3d K_loc =
        (Eigen::Matrix3d() << 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 3.0)
            .finished();

    // DG volume term has no inter-cell coupling, so K is block diagonal.
    for (std::size_t cell_id = 0;
         cell_id < static_cast<std::size_t>(mesh.numCells()); ++cell_id) {
      const auto cell_dofs = dof_handler.getCellToDof()[cell_id];
      for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
          expected.K(cell_dofs[i], cell_dofs[j]) = K_loc(i, j);
        }
      }
    }
    expected.has_K = true;

    // M analytical expression for the same case.
    // With FeSpaceModalLegendreDQ<2> order=1, basis functions on [-1,1]^2 are:
    //   phi0 = 1/2, phi1 = (sqrt(3)/2) * xhat, phi2 = (sqrt(3)/2) * yhat
    // These are orthonormal on [-1,1]^2:
    //   int_{[-1,1]^2} phi_i * phi_j dxhat dyhat = delta_ij
    // The physical integral involves the Jacobian of the map [-1,1]^2 -> K:
    //   M_loc(i,j) = int_K phi_i phi_j dx = |det J| * delta_ij
    // For a 0.5x0.5 cell: |det J| = (h/2)^2 = (0.5/2)^2 = 1/16.
    // Therefore: M_loc = (1/16) * I.
    const Eigen::Matrix3d M_loc = (1.0 / 16.0) * Eigen::Matrix3d::Identity();

    // As for K, DG mass has only cell-local coupling, so global M is block
    // diagonal with one local block per cell mapped through cell->dof.
    for (std::size_t cell_id = 0;
         cell_id < static_cast<std::size_t>(mesh.numCells()); ++cell_id) {
      const auto cell_dofs = dof_handler.getCellToDof()[cell_id];
      for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
          expected.M(cell_dofs[i], cell_dofs[j]) = M_loc(i, j);
        }
      }
    }
    expected.has_M = true;

    // IA analytical expression for the same case.
    // Weak form (test in rows i, trial in columns j):
    //   IA(i,j) = int_{dK} bc * (grad_x(phi_j) dot n) * phi_i ds,
    // with bc = -1 on boundary faces and bc = -0.5 on interior faces.
    //
    // Basis on reference cell [-1,1]^2:
    //   phi_0 = 1/2,  phi_1 = (sqrt(3)/2) * xhat,  phi_2 = (sqrt(3)/2) * yhat
    //   grad_hat(phi_1) = (sqrt(3)/2, 0), grad_hat(phi_2) = (0, sqrt(3)/2)
    //
    // Affine map F: (xhat,yhat) -> (x,y), Jacobian
    //   J = diag(hx/2, hy/2),  grad_x(phi) = J^{-T} grad_hat(phi).
    // For hx = hy = 0.5 (2x2 cells in [0,1]^2):
    //   J = diag(1/4, 1/4), J^{-T} = diag(4, 4),
    //   grad_x(phi_1) = (2*sqrt(3), 0), grad_x(phi_2) = (0, 2*sqrt(3)).
    //
    // Example (cell 0, left-bottom), i=0, j=1:
    //   IA(0,1) = sum_{f in dK} bc_f * (grad_x(phi_1).n_f) * int_f phi_0 ds
    //           = (-1)   * (-2*sqrt(3)) * (1/4)   // left boundary face
    //             +(-0.5) * (+2*sqrt(3)) * (1/4)   // right interior face
    //           = sqrt(3)/2 - sqrt(3)/4
    //           = sqrt(3)/4.
    //
    // Therefore, on each cell local block:
    //   IA_loc(1,1) = IA_loc(2,2) = -9/4,
    //   IA_loc(0,1) = s_x * sqrt(3)/4,
    //   IA_loc(0,2) = s_y * sqrt(3)/4,
    // where s_x = +1 for left cells, -1 for right cells,
    // and   s_y = +1 for bottom cells, -1 for top cells.
    const double sq3 = std::sqrt(3.0);
    const double off = sq3 / 4.0;
    const double diag = -9.0 / 4.0;
    for (std::size_t cell_id = 0;
         cell_id < static_cast<std::size_t>(mesh.numCells()); ++cell_id) {
      const auto cell_dofs = dof_handler.getCellToDof()[cell_id];
      const geometry::Cell<2, double, index_t> cell(
          mesh, cell_id, geometry::CellInitBBox);
      const auto& bbox = cell.bbox();
      const double cx = 0.5 * (bbox(0, 0) + bbox(0, 1));
      const double cy = 0.5 * (bbox(1, 0) + bbox(1, 1));
      const double sx = cx < 0.5 ? 1.0 : -1.0;
      const double sy = cy < 0.5 ? 1.0 : -1.0;

      Eigen::Matrix3d IA_loc = Eigen::Matrix3d::Zero();
      IA_loc(0, 1) = sx * off;
      IA_loc(0, 2) = sy * off;
      IA_loc(1, 1) = diag;
      IA_loc(2, 2) = diag;

      for (Eigen::Index i = 0; i < 3; ++i) {
        for (Eigen::Index j = 0; j < 3; ++j) {
          expected.IA(cell_dofs[i], cell_dofs[j]) = IA_loc(i, j);
        }
      }
    }
    expected.has_IA = true;

    // IAn analytical expression for the same case.
    // Weak form (local matrix rows = test on neighbor cell, columns =
    // trial on current cell):
    //   IAn(j,i) = int_e 0.5 * (grad_x(phi_i^K) dot n_K) * phi_j^N ds
    // where K is the current cell, N is the neighboring cell across e.
    //
    // For order=1 modal basis and hx=hy=0.5:
    //   grad_x(phi_1) = (2*sqrt(3), 0), grad_x(phi_2) = (0, 2*sqrt(3)),
    //   grad_x(phi_0) = 0.
    // Along one face, with ds = h/2 d(hat{s}) and h=0.5:
    //   int_e phi_0^N ds = 1/4,
    //   int_e phi_1^N ds = +/- sqrt(3)/4 on vertical faces,
    //   int_e phi_2^N ds = +/- sqrt(3)/4 on horizontal faces.
    // This yields per-interface blocks (rows=j on neighbor, cols=i on current):
    // - vertical interface: column i=1 has [ +/-sqrt(3)/4, -3/4, 0 ]^T
    // - horizontal interface: column i=2 has [ +/-sqrt(3)/4, 0, -3/4 ]^T
    // with the +/- sign in row j=0 set by n_K orientation.
    for (std::size_t cell_id = 0;
         cell_id < static_cast<std::size_t>(mesh.numCells()); ++cell_id) {
      const auto cell_dofs = dof_handler.getCellToDof()[cell_id];
      const geometry::Cell<2, double, index_t> cell(
          mesh, cell_id, geometry::CellInitBBox);
      const auto& bbox = cell.bbox();
      const double cx = 0.5 * (bbox(0, 0) + bbox(0, 1));
      const double cy = 0.5 * (bbox(1, 0) + bbox(1, 1));

      const auto n_neighs = mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
        const auto neigh_dofs = dof_handler.getCellToDof()[neigh_cell_id];
        const geometry::Cell<2, double, index_t> neigh_cell(
            mesh, neigh_cell_id, geometry::CellInitBBox);
        const auto& bbox_n = neigh_cell.bbox();
        const double cx_n = 0.5 * (bbox_n(0, 0) + bbox_n(0, 1));
        const double cy_n = 0.5 * (bbox_n(1, 0) + bbox_n(1, 1));

        const double dx = cx_n - cx;
        const double dy = cy_n - cy;

        Eigen::Matrix3d IAn_face = Eigen::Matrix3d::Zero();
        if (std::abs(dx) > std::abs(dy)) {
          // Vertical interface: n_K = (+/-1, 0), non-zero trial column i=1.
          const double s = dx > 0.0 ? 1.0 : -1.0;
          IAn_face(0, 1) = s * sq3 / 4.0;
          IAn_face(1, 1) = -3.0 / 4.0;
        } else {
          // Horizontal interface: n_K = (0, +/-1), non-zero trial column i=2.
          const double s = dy > 0.0 ? 1.0 : -1.0;
          IAn_face(0, 2) = s * sq3 / 4.0;
          IAn_face(2, 2) = -3.0 / 4.0;
        }

        for (Eigen::Index j = 0; j < 3; ++j) {
          for (Eigen::Index i = 0; i < 3; ++i) {
            expected.IAn(neigh_dofs[j], cell_dofs[i]) += IAn_face(j, i);
          }
        }
      }
    }
    expected.has_IAn = true;
  }

  return expected;
}

AnalyticalCheckStatus printComputedVsExpectedMatrixForValidation(
    const std::string& name,
    const la::SparseMatrix& computed,
    const Eigen::MatrixXd& expected,
    bool has_expected,
    double tol = 1e-12) {
  printDenseMatrixForValidation(name, computed);

  if (!has_expected) {
    std::cout << "\n"
              << name << " expected (dense) = [not implemented yet]"
              << std::endl;
    std::cout << "[" << name << " analytical check] SKIPPED" << std::endl;
    return AnalyticalCheckStatus::NotImplemented;
  }

  printDenseEigenMatrixForValidation(name + " expected", expected);
  const auto computed_dense = computed.toEigenDense();
  const double max_err = (computed_dense - expected).cwiseAbs().maxCoeff();
  std::cout << "[" << name << " analytical check] "
            << (max_err <= tol ? "PASS" : "FAIL")
            << " (max|computed - expected|=" << std::scientific
            << std::setprecision(4) << max_err << ", tol=" << tol << ")"
            << std::endl;
  return max_err <= tol ? AnalyticalCheckStatus::Pass
                        : AnalyticalCheckStatus::Fail;
}

AnalyticalCheckSummary printDenseSystemForValidation(
    const la::SparseMatrix& A,
    const la::SparseMatrix& K,
    const la::SparseMatrix& M,
    const la::SparseMatrix& IA,
    const la::SparseMatrix& IA_t,
    const la::SparseMatrix& SA,
    const la::SparseMatrix& IAn,
    const la::SparseMatrix& IAn_t,
    const la::SparseMatrix& SAn,
    const la::SparseMatrix& dGA,
    const la::Vector& rhs,
    const la::Vector& rhs_vol,
    const la::Vector& rhs_dir,
    const auto& mesh,
    const auto& dof_handler,
    std::size_t order,
    std::size_t n_cells,
    const std::string& mesh_kind) {
  // First step in debug mode: compute all analytical expected matrices.
  // The container includes availability flags so we can add matrix formulas
  // progressively while keeping a stable dump/report interface.
  const auto expected = computeAnalyticalExpectedMatricesForDebug(
      mesh, dof_handler, order, mesh_kind);

  const auto A_dense = A.toEigenDense();
  const auto K_dense = K.toEigenDense();
  const auto IA_dense = IA.toEigenDense();
  const auto IA_t_dense = IA_t.toEigenDense();
  const auto SA_dense = SA.toEigenDense();
  const auto IAn_dense = IAn.toEigenDense();
  const auto IAn_t_dense = IAn_t.toEigenDense();
  const auto SAn_dense = SAn.toEigenDense();
  const auto A_reconstructed =
      K_dense + IA_dense + SA_dense + IAn_dense + SAn_dense;
  const auto A_diff = (A_dense - A_reconstructed).cwiseAbs().maxCoeff();
  const auto IA_t_diff =
      (IA_t_dense - IA_dense.transpose()).cwiseAbs().maxCoeff();
  const auto IAn_t_diff =
      (IAn_t_dense - IAn_dense.transpose()).cwiseAbs().maxCoeff();
  constexpr double transpose_tol = 1e-12;

  std::cout << "\n========== ASSEMBLY VALIDATION DUMP ==========" << std::endl;
  std::cout << "Polynomial order: " << order << std::endl;
  std::cout << "Number of cells : " << n_cells << std::endl;
  std::cout << "Global DOFs     : " << dof_handler.ndofsGlobal() << std::endl;

  std::cout << "\nCell -> global DOF map:" << std::endl;
  for (std::size_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    const auto cell_dofs = dof_handler.getCellToDof()[cell_id];
    std::cout << "  cell " << cell_id << ": ";
    for (std::size_t j = 0; j < static_cast<std::size_t>(cell_dofs.size());
         ++j) {
      std::cout << cell_dofs[j]
                << (j + 1 == static_cast<std::size_t>(cell_dofs.size()) ? ""
                                                                        : " ");
    }
    std::cout << std::endl;
  }

  std::cout << "\nReconstruction check:" << std::endl;
  std::cout << "  max|A - (K + IA + SA + IAn + SAn)| = " << A_diff << std::endl;

  const auto status_K = printComputedVsExpectedMatrixForValidation(
      "K (volume stiffness)", K, expected.K, expected.has_K);
  const auto status_M = printComputedVsExpectedMatrixForValidation(
      "M (mass/projection)", M, expected.M, expected.has_M);
  const auto status_IA = printComputedVsExpectedMatrixForValidation(
      "IA (same-cell interior average)", IA, expected.IA, expected.has_IA);
  printDenseMatrixForValidation("IA_t (assembled transpose)", IA_t);
  const auto status_IA_t = IA_t_diff <= transpose_tol
                               ? AnalyticalCheckStatus::Pass
                               : AnalyticalCheckStatus::Fail;
  std::cout << "[IA_t transpose check] "
            << (status_IA_t == AnalyticalCheckStatus::Pass ? "PASS" : "FAIL")
            << " (max|IA_t - IA^T|=" << std::scientific << std::setprecision(4)
            << IA_t_diff << ", tol=" << transpose_tol << ")" << std::endl;
  const auto status_SA = printComputedVsExpectedMatrixForValidation(
      "SA (same-cell penalty)", SA, expected.SA, expected.has_SA);
  const auto status_IAn = printComputedVsExpectedMatrixForValidation(
      "IAn (neighbor interior average)", IAn, expected.IAn, expected.has_IAn);
  printDenseMatrixForValidation("IAn_t (assembled transpose)", IAn_t);
  const auto status_IAn_t = IAn_t_diff <= transpose_tol
                                ? AnalyticalCheckStatus::Pass
                                : AnalyticalCheckStatus::Fail;
  std::cout << "[IAn_t transpose check] "
            << (status_IAn_t == AnalyticalCheckStatus::Pass ? "PASS" : "FAIL")
            << " (max|IAn_t - IAn^T|=" << std::scientific
            << std::setprecision(4) << IAn_t_diff << ", tol=" << transpose_tol
            << ")" << std::endl;
  const auto status_SAn = printComputedVsExpectedMatrixForValidation(
      "SAn (neighbor penalty)", SAn, expected.SAn, expected.has_SAn);
  const auto status_dGA = printComputedVsExpectedMatrixForValidation(
      "dGA (K + SA + SAn)", dGA, expected.dGA, expected.has_dGA);
  const auto status_A = printComputedVsExpectedMatrixForValidation(
      "A (full DG operator)", A, expected.A, expected.has_A);

  AnalyticalCheckSummary summary;
  summary.entries = {{
      {"K (volume stiffness)", status_K},
      {"M (mass/projection)", status_M},
      {"IA (same-cell interior average)", status_IA},
      {"IA_t transpose", status_IA_t},
      {"SA (same-cell penalty)", status_SA},
      {"IAn (neighbor interior average)", status_IAn},
      {"IAn_t transpose", status_IAn_t},
      {"SAn (neighbor penalty)", status_SAn},
      {"dGA (K + SA + SAn)", status_dGA},
      {"A (full DG operator)", status_A},
  }};

  for (const auto& [_, status] : summary.entries) {
    if (status == AnalyticalCheckStatus::Pass) {
      ++summary.pass_count;
    } else if (status == AnalyticalCheckStatus::Fail) {
      ++summary.fail_count;
    } else {
      ++summary.not_impl_count;
    }
  }

  printDenseVectorForValidation("rhs_volume", rhs_vol);
  printDenseVectorForValidation("rhs_dirichlet", rhs_dir);
  printDenseVectorForValidation("rhs_total", rhs);
  std::cout << "==============================================\n" << std::endl;

  return summary;
}

ProbInfo solveAndComputeError(const auto& mesh, std::size_t mesh_index = 0) {
  constexpr std::size_t order = 1;
  const std::string mesh_kind = "sqr";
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
      Mprj(dof_handler);
  la::SparseMatrix IA(dof_handler), IA_t(dof_handler), SA(dof_handler),
      IAn(dof_handler), IAn_t(dof_handler), SAn(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler),
      rhs_const(dof_handler), rhs_vol(dof_handler), rhs_dir(dof_handler);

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
    // There should be no transpose in IA added, as we are using cellwise
    //  DOFs and the face integrals are counted twice, once for each cell
    // A.insertValues(
    //    int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    // A.insertValues(
    //    int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);
    // dGA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    dGA.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);
    // A.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    A.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // Store interior average and penalty terms in separate
    // matrices for diagnostics.
    // IA matrix: interior average coupling (grad*n term)
    // SA matrix: symmetric penalty term (grad stabilization)
    // IA.insertValues(int_qfree.getIntegral(&wf_IA).data(), ii, ii, ndof);
    IA.insertValues(int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof);
    IA_t.insertValues(
        int_smplx.getIntegral(&wf_IA).data(), ii, ii, ndof, la::RowMajor);

    // IA.insertValues(
    //     int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof, la::RowMajor);
    // IA.insertValues(
    //     int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // SA.insertValues(int_qfree.getIntegral(&wf_SA).data(), ii, ii, ndof);
    SA.insertValues(int_smplx.getIntegral(&wf_SA).data(), ii, ii, ndof);

    // Assemble RHS volume load and Dirichlet boundary contribution.
    rhs.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);
    rhs_vol.insertValues(int_smplx.getIntegral(&wf_F).data(), ii, ndof);

    // Reference solution and constant projection RHSs
    //  (for error computation and non trivial kernel purposes)
    rhs_exact.insertValues(
        int_smplx.getIntegral(&wf_rhs_exact).data(), ii, ndof);
    rhs_const.insertValues(
        int_smplx.getIntegral(&wf_rhs_const).data(), ii, ndof);

    // Boundary contribution
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);
    rhs_dir.insertValues(
        int_smplx.getIntegral(&wf_F_dirichlet).data(), ii, ndof);

    // Validation: compare simplexified vs quadrature-free integrals.
    // Both methods should produce similar results for the
    // same integral. If difference exceeds 1e-8 threshold,
    // warns of potential integration issues.
    // const auto check = [&](auto wf, index_t nid = 0) {
    //   const double err = 0 ;
    //       // (int_smplx.getIntegral(wf, nid) - int_qfree.getIntegral(wf,
    //       nid))
    //       //    .cwiseAbs()
    //       //    .maxCoeff();
    //   if (err > 1e-8) {
    //     std::cout << "err: " << err << std::endl;
    //     std::cout << "WARNING: large integration error in "
    //               << "assembly!!" << std::endl;
    //   }
    // };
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
      // A.insertValues(
      //     int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
      //     la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);
      dGA.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);

      // Store split neighbor contributions
      IAn.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof);
      IAn_t.insertValues(
          int_smplx.getIntegral(&wf_IAn, ni).data(), ii, iin, ndof,
          la::RowMajor);
      // IAn.insertValues(
      //     int_smplx.getIntegral(&wf_IAn, ni).data(), iin, ii, ndof,
      //     la::RowMajor);
      SAn.insertValues(
          int_smplx.getIntegral(&wf_SAn, ni).data(), iin, ii, ndof);

      // check(&wf_IAn, ni);
      // check(&wf_SAn, ni);
    }
  }

  // Compress all matrices after assembly
  A.compress();
  K.compress();
  dGA.compress();
  rhs.compress();
  rhs_vol.compress();
  rhs_dir.compress();
  Mprj.compress();
  rhs_exact.compress();
  rhs_const.compress();

  IA.compress();
  IA_t.compress();
  SA.compress();
  IAn.compress();
  IAn_t.compress();
  SAn.compress();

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

  const auto analytical_summary = printDenseSystemForValidation(
      A, K, Mprj, IA, IA_t, SA, IAn, IAn_t, SAn, dGA, rhs, rhs_vol, rhs_dir,
      mesh, dof_handler, order, mesh.numCells(), mesh_kind);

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
  const auto errH1 = assemble::dg::computeError(dof_handler, x, u_exact, dGA);

  std::cout << "\nL2 Error (matrix-based): " << errL2 << "\n";
  std::cout << "L2 Error (integration-based): " << errL2int << "\n\n";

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
      .errH1 = errH1,
      .h = h,
      .analytical_summary = analytical_summary};
}

TEST(ExprLaplacianTest, Fixed2x2SquareMesh) {
  const auto mesh = geometry::mesh2d::rectangle<double, index_t>(
      {0.0, 0.0}, {1.0, 1.0}, {2, 2}, false);

  const auto info = solveAndComputeError(mesh, 0);
  std::cout << "Mesh diameter: " << info.h << std::endl;
  std::cout << "L2 Error (matrix): " << info.errL2 << std::endl;
  std::cout << "L2 Error (integration): " << info.errL2int << std::endl;
  std::cout << "DG Error: " << info.errH1 << std::endl;
  printAnalyticalCheckSummaryAligned(info.analytical_summary);

  const bool passed = (info.analytical_summary.fail_count == 0);
  EXPECT_TRUE(passed) << "Analytical checks failed: "
                      << info.analytical_summary.fail_count;
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
