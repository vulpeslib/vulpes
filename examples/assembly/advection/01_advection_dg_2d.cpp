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

// Author: Pedro Peixoto <ppeixoto@usp.br>
// Description: DG advection solver on periodic polytopic meshes
//              Solves: u_t + c.grad(u) = 0 with periodic boundary conditions
//              Uses upwind flux (no penalty), RK4 time integration
//
// ============================================================================
// DISCONTINUOUS GALERKIN FORMULATION FOR LINEAR ADVECTION
// ============================================================================
//
// +---------------------------------------------------------------------------+
// | STRONG FORM (PDE)
// +---------------------------------------------------------------------------+
//
// Find u(t,x): [0,T] x Omega -> R such that:
//
//   du/dt + c . grad(u) = 0     in Omega x (0,T]
//   u(0,x) = u_0(x)             initial condition
//   u periodic                   on boundary of Omega (periodic BC)
//
// where:
//   - Omega in R^2 is the computational domain (unit square with periodic wrap)
//   - c = (c_x, c_y) in R^2 is a constant velocity field (TODO: make this a variable function)
//   - T > 0 is the final time
//
// +---------------------------------------------------------------------------+
// | DISCRETE SPACES
// +---------------------------------------------------------------------------+
//
// Partition the domain: Omega = union_K K  where {K} is a
// triangulation/polytopic mesh
//
// Finite element space: V_h = { v in L^2(Omega) : v|_K in P_p(K) for all K }
//
// where:
//   - P_p(K) is the space of polynomials of degree <= p on element K
//   - p in {0,1,2,...} is the polynomial order (discontinuous across elements)
//   - Basis: modal orthogonal Legendre polynomials on bounding boxes of
//   polygons
//     (For polytopic/polygonal elements, basis functions are defined on
//     axis-aligned
//      bounding boxes and restricted to the physical polygon via modal
//      representation)
//   - Dimension: dim(V_h) = N = sum_K (p+1) = (p+1) x num_cells
//
// Discrete solution: u_h(t) = sum_i u_i(t) phi_i(x)  where phi_i are basis
//
// +---------------------------------------------------------------------------+
// | DG WEAK FORMULATION
// +---------------------------------------------------------------------------+
//
// Time-continuous: For each K and for all v_h in P_p(K):
//
//   int_K (du_h/dt) v_h dx + int_K (c . grad(u_h)) v_h dx
//     - int_dK (c . n) u_h v_h ds = 0
//
// Apply integration by parts to advection term:
//   int_K (c·grad(u)) v dx = -int_K u (c·grad(v)) dx + int_dK (c·n) u v ds
//
// Substitute into PDE and rearrange:
//   int_K (du/dt) v dx - int_K u (c·grad(v)) dx + int_dK (c·n) u v ds = 0
//
// In DG, element boundaries are interior faces. Replace boundary integral with
// upwind flux and interior face jumps (for DG discontinuities):
//
//   int_K (du/dt) v dx = int_K u (c·grad(v)) dx - int_{interior faces} (c·n)
//   u_upwind [v] ds
//
// where the upwind flux u_upwind is chosen as:
//   u_upwind = u_h^+     if (c . n) >= 0  (outflow from K, take interior)
//   u_upwind = u_h^-     if (c . n) < 0   (inflow to K, take neighbor)
//
// +---------------------------------------------------------------------------+
// | SEMIDISCRETE SYSTEM
// +---------------------------------------------------------------------------+
//
// Standard form used by both integrators in this example:
//   M du/dt = A*u - F(t)
// with F(t)=0 for pure advection.
//
// For u_t + c.grad(u) = 0, the discrete operator A is assembled from:
//   int(du/dt)v = int u(c·grad(v))dx - int_faces(c·n)u_upwind·v ds
//
// Therefore A*u corresponds directly to:
//   +int u(c·grad(v))dx - int_faces(c·n)u_upwind·v ds
// (no additional external minus is applied to A in the time integrators).
//
// +---------------------------------------------------------------------------+
// | TIME INTEGRATION
// +---------------------------------------------------------------------------+
//
// Time integrators in this file both consume the same linear operator A as:
//   rhs = A*u - F(t), then solve M*k = rhs.
// So sign consistency must be enforced in assembly of A itself.
//
// ============================================================================

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <type_traits>

#include <Eigen/Eigenvalues>

#include "examples/assembly/advection/advection_physics.hpp"
#include "examples/assembly/advection/rk4_integrator.hpp"
#include "examples/assembly/advection/dg_assembly.hpp"
#include "examples/assembly/advection/export_utils.hpp"
#include "examples/assembly/advection/integrator_comparison.hpp"

#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"
#include "vulpes/utils/io.hpp"

using json = nlohmann::json;

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;

// ============================================================================
// JSON Configuration Parser
// ============================================================================

json parseCmdOptions(int argc, char* argv[]) {
  std::string filename = "./parameters_advection.json";
  if (argc > 1 && std::string(argv[1]).find(".json") != std::string::npos) {
    filename = std::string(argv[1]);
  }

  std::cout << "Attempting to read settings from: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    std::cout << "WARNING: cannot open file " << filename << std::endl;
    std::cout << "Will use command-line arguments or defaults." << std::endl;
    return json();  // Return empty JSON
  }

  json settings = json::parse(f);
  std::cout << "Successfully loaded settings from " << filename << std::endl;
  return settings;
}

// ============================================================================
// Mesh loading
// ============================================================================

auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "/workspaces/vulpes/test/data/") {
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (n_lvls > 8) {
    n_lvls = 8;  // Cap at available meshes
  }

  if (n_lvls > 0) {
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      meshes.push_back(geometry::mesh2d::read<double, index_t>(
          base_path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
          "_voronoi.vtu"));
    }
  } else {
    meshes.push_back(geometry::mesh2d::read<double, index_t>(
        "/workspaces/vulpes/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

// ============================================================================
// Utilities
// ============================================================================

// Multiplies euler_matrix (Eigen::MatrixXd) by dof_values (la::Vector), prints and returns as la::Vector
template <typename DofHandlerType>
la::Vector multiplyEulerMatrixWithDofValues(
  const Eigen::MatrixXd& euler_matrix,
  const DofHandlerType& dof_handler,
  const la::Vector& dof_values) {
  // Convert la::Vector to Eigen::VectorXd
  Eigen::Map<const Eigen::VectorXd> dof_eigen = dof_values.toEigenMap();
  Eigen::VectorXd result_eigen = euler_matrix * dof_eigen;

  // Print result side-by-side with original DOF values
  std::cout << "\n=== Result of Euler Matrix * DOF Values (side-by-side) ===" << std::endl;
  Eigen::Map<const Eigen::VectorXd> dof_eigen_orig = dof_values.toEigenMap();
  std::cout << std::setw(8) << "Index" << std::setw(24) << "DOF Value" << std::setw(24) << "Result Value" << std::endl;
  for (Eigen::Index i = 0; i < result_eigen.size(); ++i) {
    std::cout << std::setw(8) << i
              << std::setw(24) << std::scientific << std::setprecision(6) << dof_eigen_orig(i)
              << std::setw(24) << std::scientific << std::setprecision(6) << result_eigen(i)
              << std::endl;
  }
  std::cout << "=== End Result ===\n" << std::endl;

  // Create la::Vector to return
  la::Vector result_vec(dof_handler);
  std::vector<double> result_std(result_eigen.data(), result_eigen.data() + result_eigen.size());
  std::vector<PetscInt> indices(result_eigen.size());
  for (PetscInt i = 0; i < result_eigen.size(); ++i) indices[i] = i;
  result_vec.insertValues(result_std.data(), indices.data(), result_eigen.size(), INSERT_VALUES);
  result_vec.compress();
  return result_vec;
}

void printRk4StabilityDiagnostic(
    const la::SparseMatrix& M,
    const la::SparseMatrix& A,
    real_t dt) {
  const auto [n_loc, n_glob] = M.getMatrixSizes();
  (void)n_loc;

  // Keep this as a lightweight debug aid for tiny systems only.
  if (n_glob > 128) {
    return;
  }

  const Eigen::MatrixXd M_dense = M.toEigenDense();
  const Eigen::MatrixXd A_dense = A.toEigenDense();

  Eigen::FullPivLU<Eigen::MatrixXd> lu_M(M_dense);
  if (!lu_M.isInvertible()) {
    std::cout << "[DEBUG-RK4] Skipping spectral check: mass matrix not invertible"
              << std::endl;
    return;
  }

  const Eigen::MatrixXd MinvA = lu_M.solve(A_dense);
  Eigen::ComplexEigenSolver<Eigen::MatrixXd> eig_solver(MinvA);
  if (eig_solver.info() != Eigen::Success) {
    std::cout << "[DEBUG-RK4] Skipping spectral check: eigenvalue computation failed"
              << std::endl;
    return;
  }

  const auto eigvals = eig_solver.eigenvalues();
  const Eigen::MatrixXd sym_A = 0.5 * (A_dense + A_dense.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> sym_eig(sym_A);
  const bool sym_ok = (sym_eig.info() == Eigen::Success);
  const double max_sym_eig = sym_ok
      ? sym_eig.eigenvalues().maxCoeff()
      : std::numeric_limits<double>::quiet_NaN();

  auto rk4_max_amp = [&](double dt_eval) {
    double max_amp_local = 0.0;
    for (Eigen::Index i = 0; i < eigvals.size(); ++i) {
      const std::complex<double> z = dt_eval * eigvals(i);
      const std::complex<double> R =
          1.0 + z + 0.5 * z * z + (1.0 / 6.0) * z * z * z +
          (1.0 / 24.0) * z * z * z * z;
      max_amp_local = std::max(max_amp_local, std::abs(R));
    }
    return max_amp_local;
  };

  double max_real = -std::numeric_limits<double>::infinity();
  double min_real = std::numeric_limits<double>::infinity();
  double max_abs_imag = 0.0;
  std::size_t n_pos_real = 0;
  double max_pos_real = 0.0;
  const double max_amp = rk4_max_amp(dt);

  for (Eigen::Index i = 0; i < eigvals.size(); ++i) {
    const std::complex<double> lambda = eigvals(i);
    max_real = std::max(max_real, lambda.real());
    min_real = std::min(min_real, lambda.real());
    max_abs_imag = std::max(max_abs_imag, std::abs(lambda.imag()));
    if (lambda.real() > 1e-12) {
      ++n_pos_real;
      max_pos_real = std::max(max_pos_real, lambda.real());
    }
  }

  const auto old_prec = std::cout.precision();
  std::cout << std::setprecision(16);

  std::cout << "\n[DEBUG-RK4] Spectral check of M^{-1}A (n=" << n_glob << ")"
            << std::endl;
  
  // Sanity check: verify one eigenvalue by direct matrix-vector multiply
  if (eigvals.size() > 0 && eig_solver.eigenvectors().cols() > 0) {
    const std::complex<double> lambda0 = eigvals(0);
    const Eigen::VectorXcd v0 = eig_solver.eigenvectors().col(0);
    const Eigen::VectorXcd MinvA_v0 = MinvA * v0;
    const Eigen::VectorXcd lambda_v0 = lambda0 * v0;
    const double residual = (MinvA_v0 - lambda_v0).norm();
    std::cout << "[DEBUG-RK4] Eigenpair verification: ||M^{-1}A*v - lambda*v|| = "
              << residual << std::endl;
  }
  
  std::cout << "[DEBUG-RK4] Re(lambda) range: [" << min_real << ", "
            << max_real << "]" << std::endl;
  std::cout << "[DEBUG-RK4] max |Im(lambda)|: " << max_abs_imag << std::endl;
  std::cout << "[DEBUG-RK4] #eigs with Re(lambda)>0: " << n_pos_real
            << std::endl;
  if (n_pos_real > 0) {
    std::cout << "[DEBUG-RK4] max positive Re(lambda): " << max_pos_real
              << std::endl;
  }
  std::cout << "[DEBUG-RK4] max |R(dt*lambda)|: " << max_amp << std::endl;
  std::cout << "[DEBUG-RK4] RK4 linear stability condition suggests max |R|<=1"
            << std::endl;

  if (sym_ok) {
    std::cout << "[DEBUG-RK4] lambda_max((A+A^T)/2): " << max_sym_eig
              << std::endl;
    const double A_norm = A_dense.norm();
    const double asym_norm = (A_dense - A_dense.transpose()).norm();
    std::cout << "[DEBUG-RK4] ||A - A^T|| / ||A||: " << asym_norm / A_norm
              << " (asymmetry ratio)" << std::endl;
  } else {
    std::cout << "[DEBUG-RK4] Symmetric-part eigen solve failed" << std::endl;
  }

  // If Re(lambda)>0, the semidiscrete linear system has true growth modes.
  // In that case, dt scaling cannot restore asymptotic contractivity.
  if (n_pos_real > 0) {
    std::cout << "[DEBUG-RK4] WARNING: Re(lambda)>0 detected; linear growth exists"
              << " even as dt->0. CFL reduction alone is not a full fix."
              << std::endl;
  } else if (max_amp > 1.0 + 1e-12) {
    double lo = 0.0;
    double hi = 1.0;
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      if (rk4_max_amp(mid * dt) <= 1.0) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const double stable_scale = lo;
    const double suggested_dt = 0.95 * stable_scale * dt;
    std::cout << "[DEBUG-RK4] Suggested dt scale <= " << stable_scale
              << " (safety: use ~95% of this)" << std::endl;
    std::cout << "[DEBUG-RK4] Suggested dt ~ " << suggested_dt << std::endl;
  }

  std::cout << std::setprecision(old_prec);
}

void printMeshKindOptions() {
  std::cout << "Available mesh kinds:\n"
            << "  voronoi_periodic  : Voronoi meshes from test/data/mesh/ "
               "(periodic)\n"
            << std::endl;
}

template <typename DofHandlerType>
la::Vector printInitialConditionPerCellIfMesh0(
  const DofHandlerType& dof_handler,
  const la::Vector& u_init_proj,
  std::size_t mesh_index) {
  if (mesh_index != 0 || mpi::rank() != 0) {
    return la::Vector(dof_handler);
  }

  const auto& cell_to_dof = dof_handler.getCellToDof();
  std::cout << "\n=== Initial Condition Coefficients Per Cell (mesh_index = 0) ==="
            << std::endl;
  for (index_t cell_id = 0; cell_id < cell_to_dof.size(); ++cell_id) {
    const auto ii = cell_to_dof[cell_id];
    std::cout << "[Cell " << cell_id << "] DOFs: ";
    for (index_t k = 0; k < ii.size(); ++k) {
      std::cout << ii[k] << (k + 1 < ii.size() ? ", " : "");
    }
    std::cout << " | u0 coeffs: ";
    for (index_t k = 0; k < ii.size(); ++k) {
      double val = u_init_proj.getValue(ii[k]);
      std::cout << std::scientific << std::setprecision(6)
                << val
                << (k + 1 < ii.size() ? ", " : "");
    }
    std::cout << std::endl;
  }
  std::cout << "=== End Initial Condition Coefficients Per Cell ===\n" << std::endl;
  return u_init_proj;
}

template <typename MeshType, typename DofHandlerType>
Eigen::MatrixXd printCellBlockConnectionsIfMesh0(
  const MeshType& mesh,
    const DofHandlerType& dof_handler,
    const la::SparseMatrix& M,
    const la::SparseMatrix& A,
    std::size_t mesh_index,
    real_t dt) {
  if (mesh_index != 0 || mpi::rank() != 0) {
    return Eigen::MatrixXd();
  }

  const auto& cell_to_dof = dof_handler.getCellToDof();
  const std::size_t n_cells = cell_to_dof.size();

  const Eigen::MatrixXd M_dense = M.toEigenDense();
  const Eigen::MatrixXd A_dense = A.toEigenDense();
  constexpr double tol = 1e-14;
  const auto old_flags = std::cout.flags();
  const auto old_prec = std::cout.precision();
  std::cout << std::scientific << std::setprecision(6);

  std::cout << "\n=== Cell-Block Matrix Connectivity (mesh_index = 0) ==="
            << std::endl;
  std::cout << "Number of cells: " << n_cells << std::endl;

  for (std::size_t ci = 0; ci < n_cells; ++ci) {
    const auto ii = cell_to_dof[ci];
    std::cout << "\n[Cell " << ci << "] row DOFs: ";
    for (index_t di = 0; di < ii.size(); ++di) {
      std::cout << ii[di] << (di + 1 < ii.size() ? ", " : "");
    }
    std::cout << std::endl;

    bool printed_any_block = false;
    const auto& dual_neighs = mesh.getDualMap()[ci];
    for (std::size_t cj = 0; cj < n_cells; ++cj) {
      const auto jj = cell_to_dof[cj];

      bool has_nonzero = false;
      for (index_t r = 0; r < ii.size() && !has_nonzero; ++r) {
        for (index_t c = 0; c < jj.size(); ++c) {
          const double mij = M_dense(ii[r], jj[c]);
          const double aij = A_dense(ii[r], jj[c]);
          if (std::abs(mij) > tol || std::abs(aij) > tol) {
            has_nonzero = true;
            break;
          }
        }
      }

      if (!has_nonzero) {
        continue;
      }

      printed_any_block = true;
      bool is_geometric_neighbor = false;
      for (index_t nk = 0; nk < dual_neighs.size(); ++nk) {
        if (static_cast<std::size_t>(dual_neighs[nk]) == cj) {
          is_geometric_neighbor = true;
          break;
        }
      }

      std::cout << "  -> Coupling to cell " << cj << " (col DOFs: ";
      for (index_t dj = 0; dj < jj.size(); ++dj) {
        std::cout << jj[dj] << (dj + 1 < jj.size() ? ", " : "");
      }
      std::cout << ") [A(row=" << ci << ", col=" << cj
                << "), geometric-neighbor="
                << (is_geometric_neighbor ? "yes" : "no") << "]"
                << std::endl;

      std::cout << "     M block:" << std::endl;
      for (index_t r = 0; r < ii.size(); ++r) {
        std::cout << "       ";
        for (index_t c = 0; c < jj.size(); ++c) {
          std::cout << std::setw(14) << M_dense(ii[r], jj[c]) << " ";
        }
        std::cout << std::endl;
      }

      std::cout << "     A block:" << std::endl;
      for (index_t r = 0; r < ii.size(); ++r) {
        std::cout << "       ";
        for (index_t c = 0; c < jj.size(); ++c) {
          std::cout << std::setw(14) << A_dense(ii[r], jj[c]) << " ";
        }
        std::cout << std::endl;
      }
    }

    if (!printed_any_block) {
      std::cout << "  -> No nonzero M/A couplings for this cell." << std::endl;
    }
  }

  // Additional debug: compute MinvA and test a constant coefficient state.
  std::cout << "\n=== MinvA Conservation Check (mesh_index = 0) ==="
            << std::endl;
  Eigen::FullPivLU<Eigen::MatrixXd> lu_M(M_dense);
  if (!lu_M.isInvertible()) {
    std::cout << "[DEBUG-MINV-A] Skipping: mass matrix is not invertible"
              << std::endl;
    return Eigen::MatrixXd();
  } else {
    const Eigen::MatrixXd MinvA = lu_M.solve(A_dense);
    const Eigen::VectorXd x_ones = Eigen::VectorXd::Ones(A_dense.cols());
    const Eigen::VectorXd y = MinvA * x_ones;
    const Eigen::VectorXd rhs = A_dense * x_ones;

    std::cout << "[DEBUG-MINV-A] Computed MinvA of size " << MinvA.rows()
              << "x" << MinvA.cols() << std::endl;
    std::cout << "[DEBUG-MINV-A] Testing y = MinvA*x with x=ones" << std::endl;

    const Eigen::Index n_print = std::min<Eigen::Index>(y.size(), 20);
    std::cout << "[DEBUG-MINV-A] First " << n_print << " entries of y:";
    for (Eigen::Index i = 0; i < n_print; ++i) {
      std::cout << (i == 0 ? " " : ", ") << y(i);
    }
    std::cout << std::endl;

    const double y_inf = y.cwiseAbs().maxCoeff();
    const double y_l2 = y.norm();
    const double sum_y = y.sum();
    const double sum_rhs = rhs.sum();
    const double mass_rate_proxy = (M_dense * y).sum();

    std::cout << "[DEBUG-MINV-A] ||y||_inf = " << y_inf << std::endl;
    std::cout << "[DEBUG-MINV-A] ||y||_2   = " << y_l2 << std::endl;
    std::cout << "[DEBUG-MINV-A] sum(y)    = " << sum_y << std::endl;
    std::cout << "[DEBUG-MINV-A] sum(A*1)  = " << sum_rhs << std::endl;
    std::cout << "[DEBUG-MINV-A] sum(M*y)  = " << mass_rate_proxy
              << "  (should match sum(A*1))" << std::endl;
    std::cout << "[DEBUG-MINV-A] If the constant coefficient state is preserved,"
              << " y should be near zero." << std::endl;

    if (dt > 0.0) {
      const Eigen::MatrixXd euler_matrix =
        Eigen::MatrixXd::Identity(MinvA.rows(), MinvA.cols()) + dt * MinvA;
      const Eigen::VectorXd x1 = euler_matrix * x_ones;
      const Eigen::VectorXd delta_x = x1 - x_ones;

      std::cout << "[DEBUG-EULER] dt = " << dt << std::endl;
      std::cout << "[DEBUG-EULER] Built E = I + dt*M^{-1}A" << std::endl;
      std::cout << "[DEBUG-EULER] ||E*1 - 1||_inf = "
          << delta_x.cwiseAbs().maxCoeff() << std::endl;
      std::cout << "[DEBUG-EULER] ||E*1 - 1||_2   = "
          << delta_x.norm() << std::endl;
      std::cout << "[DEBUG-EULER] sum(E*1 - 1)    = "
          << delta_x.sum() << std::endl;

      Eigen::ComplexEigenSolver<Eigen::MatrixXd> euler_eig_solver(euler_matrix);
      if (euler_eig_solver.info() == Eigen::Success) {
        const auto euler_eigs = euler_eig_solver.eigenvalues();
        double rho_euler = 0.0;
        for (Eigen::Index i = 0; i < euler_eigs.size(); ++i) {
          rho_euler = std::max(rho_euler, std::abs(euler_eigs(i)));
        }
        std::cout << "[DEBUG-EULER] spectral radius rho(E) = " << rho_euler
                  << std::endl;
      } else {
        std::cout << "[DEBUG-EULER] spectral radius skipped: eigenvalue computation failed"
                  << std::endl;
      }

      const Eigen::Index block_rows =
          std::min<Eigen::Index>(euler_matrix.rows(), 9);
      const Eigen::Index block_cols =
          std::min<Eigen::Index>(euler_matrix.cols(), 9);
      std::cout << "[DEBUG-EULER] Top-left block of A (" << block_rows << "x"
                << block_cols << "):" << std::endl;
      for (Eigen::Index r = 0; r < block_rows; ++r) {
        std::cout << "  ";
        for (Eigen::Index c = 0; c < block_cols; ++c) {
          std::cout << std::setw(14) << A_dense(r, c) << " ";
        }
        std::cout << std::endl;
      }
      std::cout << "[DEBUG-EULER] Top-left block of MinvA (" << block_rows << "x"
                << block_cols << "):" << std::endl;
      for (Eigen::Index r = 0; r < block_rows; ++r) {
        std::cout << "  ";
        for (Eigen::Index c = 0; c < block_cols; ++c) {
          std::cout << std::setw(14) << MinvA(r, c) << " ";
        }
        std::cout << std::endl;
      }
      std::cout << "[DEBUG-EULER] Top-left block of E (" << block_rows << "x"
                << block_cols << "):" << std::endl;
      for (Eigen::Index r = 0; r < block_rows; ++r) {
        std::cout << "  ";
        for (Eigen::Index c = 0; c < block_cols; ++c) {
          std::cout << std::setw(14) << euler_matrix(r, c) << " ";
        }
        std::cout << std::endl;
      }

      return euler_matrix;
    }
  }
  std::cout << "=== End MinvA Conservation Check ===" << std::endl;

  std::cout.flags(old_flags);
  std::cout.precision(old_prec);
  std::cout << "=== End Cell-Block Matrix Connectivity ===\n" << std::endl;
  return Eigen::MatrixXd();
}



// ============================================================================
// Configuration Structures
// ============================================================================

// DG discretization configuration
struct DGConfig {
  std::size_t polynomial_order;
  std::string mesh_kind;
  std::size_t mesh_index;
};

// Time integration configuration
struct TimeIntegrationConfig {
  real_t final_time;
  real_t CFL;
  std::size_t num_snapshots;
};

// ============================================================================
// Main solver
// ============================================================================

using MeshType = decltype(std::declval<std::vector<geometry::Mesh2D<double, index_t>>>()[0]);

auto solveAdvection(
    const geometry::Mesh2D<double, index_t>& mesh,
    const advection_example::AdvectionPhysics& physics,
    const DGConfig& dg_config,
    const TimeIntegrationConfig& time_config) {
  std::cout << "\n=== Advection DG Solver ===" << std::endl;
  std::cout << "Polynomial order: " << dg_config.polynomial_order << std::endl;
  std::cout << "Mesh kind: " << dg_config.mesh_kind << ", index: " << dg_config.mesh_index
            << std::endl;
  std::cout << "T_final: " << time_config.final_time << ", CFL: " << time_config.CFL << std::endl;
  std::cout << "Velocity: (" << physics.velocityX() << ", " << physics.velocityY() << ")" << std::endl;

  const real_t vel_magnitude = physics.velocityMagnitude();
  const auto& u_init = physics.initialCondition();
  const auto& u_exact_expr = physics.exactSolution();

  advection_example::DGAssembly dg_assembly(
      mesh, physics, dg_config.polynomial_order);

  auto& dof_handler = dg_assembly.getContext().dof_handler;

  std::cout << "Total DOFs: " << dof_handler.ndofs() << std::endl;

  std::cout << "\nAssembling..." << std::endl;
  dg_assembly.assembleSystem();

  auto& M = dg_assembly.massMatrix();
  auto& A = dg_assembly.advectionMatrix();
  std::cout << "Assembly complete" << std::endl;

  // Initial and exact states are obtained through shared DG projection logic.
  la::Vector u_current = dg_assembly.projectExpression(u_init);
  la::Vector u_exact = dg_assembly.projectExpression(u_exact_expr);
  //  la::Vector dof_values = printInitialConditionPerCellIfMesh0(
  //    dof_handler, u_current, dg_config.mesh_index);

  // Compute mesh characteristic sizes and CFL-based time step.
  // For explicit DG advection on irregular meshes, stability is controlled by
  // the smallest cell scale, not the largest one.
  const real_t h_max = dg_assembly.computeMeshDiameter();
  const real_t h_min = dg_assembly.computeMinMeshDiameter();
  const auto timestep_info =
      advection_example::RK4Integrator::calculateTimestepByCFL(
          time_config.CFL, h_min, vel_magnitude, time_config.final_time,
        dg_config.polynomial_order);

  std::cout << "\n=== Time Integration ===" << std::endl;
  std::cout << "Mesh diameter (max): " << h_max << std::endl;
  std::cout << "Mesh diameter (min): " << h_min << std::endl;
  std::cout << "Time step: " << timestep_info.dt
            << ", Final time: " << time_config.final_time << std::endl;
  std::cout << "Number of steps: " << timestep_info.n_steps << std::endl;

  // Eigen::MatrixXd euler_matrix = printCellBlockConnectionsIfMesh0(
  //    mesh, dof_handler, M, A, dg_config.mesh_index, timestep_info.dt);


    // Multiply Euler matrix by DOF values and print result
  // la::Vector euler_times_dof = multiplyEulerMatrixWithDofValues(
   // euler_matrix, dof_handler, dof_values);


  // Tiny-system diagnostic to detect linear instability due to dt choice.
  printRk4StabilityDiagnostic(M, A, timestep_info.dt);

  // Force callback is delegated to the physics object.
  auto force_func = [&](real_t t, la::Vector& f) { physics.force(t, f); };

  // Choose integrator type: RK4 (use_imex=0) or RK4IMEX (use_imex=1)
  // Comparison showed they are equivalent
  const bool use_imex = 0;

  std::optional<advection_example::RK4Integrator> rk4_integrator;
  std::vector<std::pair<real_t, la::Vector>> imex_snapshots;
  real_t final_time_reached = 0.0;

  if (use_imex) {
    std::cout << "Using RK4IMEX integrator" << std::endl;
    
    using timeintegration::RK4IMEX;
    using timeintegration::TimeIntegratorDIRKIMEX;
    using RK4IMEXIntegrator = TimeIntegratorDIRKIMEX<RK4IMEX>;
    
    RK4IMEXIntegrator integrator(
        0.0,                      // initial time
        time_config.final_time,   // final time
        timestep_info.dt,         // step size
        u_current,                // initial condition
        M,                        // mass matrix
        A,                        // linear operator
        force_func);
    
    // Manually capture snapshots for IMEX integrator (no built-in snapshot support)
    imex_snapshots.reserve(time_config.num_snapshots);
    
    // Time stepping with manual snapshot capture
    while (integrator.getTime() < time_config.final_time) {
      integrator.step();
      
      // Capture snapshot at regular intervals
      double time_ratio = integrator.getTime() / time_config.final_time;
      std::size_t snapshot_index = static_cast<std::size_t>(std::round(time_ratio * (time_config.num_snapshots - 1)));
      
      if (snapshot_index < time_config.num_snapshots && 
          (imex_snapshots.empty() || snapshot_index > imex_snapshots.size() - 1)) {
        la::Vector u_snap(integrator.getSolution().getLocAndGlobSize());
        u_snap.copy(integrator.getSolution());
        imex_snapshots.emplace_back(integrator.getTime(), std::move(u_snap));
      }
    }
    
    u_current.copy(integrator.getSolution());
    final_time_reached = integrator.getTime();
  } else {
    std::cout << "Using RK4 integrator" << std::endl;
    
    rk4_integrator.emplace(
        0.0,                      // initial time
        time_config.final_time,   // final time
        timestep_info.dt,         // step size
        u_current,                // initial condition
        M,                        // mass matrix
        A,                        // linear operator
        force_func);
    
    rk4_integrator->enableSnapshots(time_config.num_snapshots);
    
    // Time stepping
    while (rk4_integrator->getTime() < time_config.final_time) {
      u_current.copy(rk4_integrator->getSolution());
      //u_current.print();
      rk4_integrator->step();

    }
    rk4_integrator->finalize();  // Ensure final snapshot captured
    
    u_current.copy(rk4_integrator->getSolution());
    final_time_reached = rk4_integrator->getTime();
  }

  const auto& snapshots = use_imex ? imex_snapshots : rk4_integrator->getSnapshots();

  std::cout << "Time integration complete (final time: " << final_time_reached
            << ")\n"
            << std::endl;

  // Step 2 feature: compute diagnostics for each snapshot.
  std::vector<advection_example::DGAssembly::Diagnostic> diagnostics;
  diagnostics.reserve(snapshots.size());
  
  for (std::size_t i = 0; i < snapshots.size(); ++i) {
    const auto& [t, u_snap] = snapshots[i];
    const auto* initial_diag = (i == 0) ? nullptr : &diagnostics[0];
    diagnostics.push_back(dg_assembly.computeDiagnostics(u_snap, t, initial_diag));
  }
  
  dg_assembly.printDiagnostics(diagnostics);

  // Step 2 feature: compute error metrics at the final time.
  // The exact solution is advected by the velocity field, so we need to evaluate it at final_time_reached.
  const auto u_exact_final_expr = physics.exactSolutionAtTime(final_time_reached);
  la::Vector u_exact_final = dg_assembly.projectExpression(u_exact_final_expr);

  // Export snapshots and mesh using utility functions.
  std::cout << "Exporting " << snapshots.size()
            << " snapshots to single VTU file..." << std::endl;
  advection_example::exportSnapshots(
      snapshots, mesh, dg_assembly, u_current, u_exact_final,
      dg_config.mesh_kind, dg_config.mesh_index, dg_config.polynomial_order);
  advection_example::exportMesh(mesh, dg_config.mesh_kind, dg_config.mesh_index);
  
  const auto errors = 
      dg_assembly.computeErrors(u_current, u_exact_final, u_exact_final_expr);

  std::cout << "L2 Error (matrix-based): " << errors.errL2 << std::endl;
  std::cout << "L2 Error (integration-based): " << errors.errL2_integral << std::endl;
  std::cout << "DG Error: " << errors.errDG << std::endl;

  // Return error metrics along with mesh diameter
  return std::make_tuple(errors, h_max);
}

// ============================================================================
// Integrator Comparison
// ============================================================================

void compareIntegrators(
    const geometry::Mesh2D<double, index_t>& mesh,
    const advection_example::AdvectionPhysics& physics,
    const DGConfig& dg_config,
    const TimeIntegrationConfig& time_config) {
  std::cout << "\n========== INTEGRATOR COMPARISON MODE ==========" << std::endl;
  std::cout << "Running RK4 vs RK4IMEX side-by-side comparison" << std::endl;

  // DG assembly
  advection_example::DGAssembly dg_assembly(mesh, physics, dg_config.polynomial_order);
  
  dg_assembly.assembleSystem();
  auto& M = dg_assembly.massMatrix();
  auto& A = dg_assembly.advectionMatrix();

  // Project initial solution
  la::Vector u_current = dg_assembly.projectExpression(physics.initialCondition());
  
  // Compute time step
  const real_t h = dg_assembly.computeMinMeshDiameter();
  const real_t vel_magnitude = physics.velocityMagnitude();
  const auto timestep_info =
      advection_example::RK4Integrator::calculateTimestepByCFL(
        time_config.CFL, h, vel_magnitude, time_config.final_time,
        dg_config.polynomial_order);

  // Force callback
  auto force_func = [&](real_t t, la::Vector& f) { physics.force(t, f); };

  // Run comparison
  auto report = advection_example::compareIntegrators<advection_example::RK4Integrator>(
      u_current, M, A, force_func, 0.0, time_config.final_time, timestep_info.dt, time_config.num_snapshots);
  
  report.print();
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  // Try to parse JSON settings first
  json settings = parseCmdOptions(argc, argv);
  bool use_json = !settings.empty();

  // Determine parameters (JSON or command-line)
  index_t order, n_lvls;
  std::string mesh_kind;
  real_t cx, cy;

  // Create configuration objects with defaults
  DGConfig dg_config;
  TimeIntegrationConfig time_config;

  if (use_json) {
    // Read from JSON
    order = settings["Space-time discretization"]["order"];
    n_lvls = settings["Mesh information"]["convergence_levels"];
    mesh_kind = settings["Mesh information"]["mesh_kind"];
    time_config.final_time = settings["Space-time discretization"]["T_final"];
    time_config.CFL = settings["Space-time discretization"]["CFL"];
    time_config.num_snapshots = settings["Space-time discretization"].value("num_snapshots", 5);
    cx = settings["Problem parameters"]["velocity_x"];
    cy = settings["Problem parameters"]["velocity_y"];

    std::cout << "\n========== Using JSON Configuration =========="
              << std::endl;
  } else {
    // Use command-line arguments
    if (argc < 3) {
      std::cout << "Usage: " << argv[0] << " <config.json>\n"
                << "   OR: " << argv[0]
                << " <order> <mesh_kind> [n_levels] [CFL]\n\n"
                << "Arguments (command-line mode):\n"
                << "  order:      polynomial order (e.g., 1, 2, 3)\n"
                << "  mesh_kind:  'voronoi_periodic'\n"
                << "  n_levels:   refinement levels (default: 0)\n"
                << "  CFL:        CFL number override (default: 0.05)\n\n"
                << "Arguments (JSON mode):\n"
                << "  config.json: path to JSON configuration file\n";
      printMeshKindOptions();
      return -1;
    }

    order = std::atoi(argv[1]);
    mesh_kind = std::string(argv[2]);
    n_lvls = (argc > 3) ? std::atoi(argv[3]) : 0;

    // Use default values for parameters not in command line
    time_config.final_time = 1.0;
    time_config.CFL = (argc > 4) ? std::atof(argv[4]) : 0.05;
    time_config.num_snapshots = 5;
    cx = 1.0;
    cy = 0.0;

    std::cout << "\n========== Using Command-Line Arguments =========="
              << std::endl;
  }

  std::cout << "\n========== Advection DG on Periodic Polytopic Meshes "
            << "===========" << std::endl;
  std::cout << "Order: " << order << ", Mesh: " << mesh_kind
            << ", Levels: " << n_lvls << std::endl;

  // Load meshes
  std::vector<geometry::Mesh2D<double, index_t>> meshes;
  if (mesh_kind == "voronoi_periodic") {
    meshes = getPeriodicMeshes2D(n_lvls);
  } else {
    std::cout << "ERROR: unknown mesh kind '" << mesh_kind << "'\n";
    std::cout
        << "Currently only 'voronoi_periodic' meshes support periodic BCs.\n";
    printMeshKindOptions();
    return -1;
  }

  std::cout << "Loaded " << meshes.size() << " mesh(es)\n" << std::endl;

  // Create physics object
  advection_example::AdvectionPhysics physics(cx, cy);
  
  // Finish configuring DG settings
  dg_config.polynomial_order = order;
  dg_config.mesh_kind = mesh_kind;
  dg_config.mesh_index = 0;

  // Check for integrator comparison mode (set via VULPES_COMPARE_INTEGRATORS env var)
  const char* compare_env = std::getenv("VULPES_COMPARE_INTEGRATORS");
  if (compare_env && std::string(compare_env) == "1") {
    // Run comparison on first mesh only for brevity
    compareIntegrators(meshes[0], physics, dg_config, time_config);
    return 0;
  }

  std::vector<double> L2_errors(meshes.size());
  std::vector<double> L2_errors_integral(meshes.size());
  std::vector<double> DG_errors(meshes.size());
  std::vector<double> h_vec(meshes.size());

  for (std::size_t i = 0; i < meshes.size(); i++) {
    std::cout << "\n>>> Processing mesh " << i + 1 << " / " << meshes.size()
              << std::endl;
    dg_config.mesh_index = i;  // Update mesh index for output naming
    const auto [errors, h] = solveAdvection(meshes[i], physics, dg_config, time_config);
    L2_errors[i] = errors.errL2;
    L2_errors_integral[i] = errors.errL2_integral;
    DG_errors[i] = errors.errDG;
    h_vec[i] = h;
  }

  if (meshes.size() > 1) {
    // Convergence analysis
    std::cout << "\n========== Convergence Analysis ==========" << std::endl;
    std::cout << std::setw(12) << "h" << std::setw(15) << "L2 Error"
              << std::setw(15) << "L2 Error Int" << std::setw(15) << "DG Error"
              << std::endl;
    std::cout << std::string(72, '-') << std::endl;

    for (std::size_t i = 0; i < meshes.size(); i++) {
      std::cout << std::scientific << std::setprecision(3) << std::setw(12)
                << h_vec[i] << std::setw(15) << L2_errors[i] << std::setw(15)
                << L2_errors_integral[i] << std::setw(15) << DG_errors[i]
                << std::endl;
    }
  }

  return 0;
}
