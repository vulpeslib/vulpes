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

#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_SCALAR_ADVECTION_UTILS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_SCALAR_ADVECTION_UTILS_HPP_

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>

#include <nlohmann/json.hpp>

#include "examples/assembly/advection/scalar/advection_dg_assembly.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/project_solution.hpp"

using json = nlohmann::json;
using real_t = double;
using index_t = int32_t;

namespace advection_example {

using SolutionSnapshot = std::pair<real_t, vulpes::la::Vector>;

struct TimeEvolutionProgress {
  explicit TimeEvolutionProgress(std::size_t total_steps_)
      : total_steps(total_steps_),
        stride((total_steps_ >= 20) ? (total_steps_ / 20) : 1) {}

  bool shouldPrint(std::size_t step) const {
    return step == 1 || step == total_steps || (step % stride == 0);
  }

  void print(std::size_t step, real_t time) const {
    const real_t progress = (total_steps > 0)
                                ? (100.0 * static_cast<real_t>(step) /
                                   static_cast<real_t>(total_steps))
                                : 100.0;

    const auto old_flags = std::cout.flags();
    const auto old_prec = std::cout.precision();

    std::cout << "  [evolution] step " << step << "/" << total_steps << " ("
              << std::fixed << std::setprecision(1) << progress
              << "%), t=" << time << std::endl;

    std::cout.flags(old_flags);
    std::cout.precision(old_prec);
  }

  std::size_t total_steps;
  std::size_t stride;
};

inline std::string buildOutputMeshLabel(
    const MeshType& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_index) {
  if (mesh_kind == "rectangle_periodic_quad" ||
      mesh_kind == "rectangle_periodic_tri") {
    const bool is_tri = (mesh_kind == "rectangle_periodic_tri");
    std::string shape = is_tri ? "tri" : "quad";

    const auto& md = mesh.getMetadata();
    if (md.ints.find("NumCells") != md.ints.end() &&
        !md.ints.at("NumCells").empty()) {
      const double n_cells =
          static_cast<double>(md.ints.at("NumCells").front());
      const double denom = is_tri ? 2.0 : 1.0;
      const double n_float = std::sqrt(n_cells / denom);
      const auto n = static_cast<int32_t>(std::llround(n_float));

      if (n > 0) {
        const double reconstructed =
            denom * static_cast<double>(n) * static_cast<double>(n);
        if (std::abs(reconstructed - n_cells) < 1e-9) {
          return "rectangle_" + shape + "_" + std::to_string(n) + "x" +
                 std::to_string(n);
        }
      }
    }
  }

  return mesh_kind + "_" + std::to_string(mesh_index);
}

inline std::string formatRealForPath(real_t value, int precision = 3) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision) << value;
  std::string s = oss.str();

  // Keep path strings compact: remove trailing zeros and dangling decimal dot.
  if (s.find('.') != std::string::npos) {
    while (!s.empty() && s.back() == '0') {
      s.pop_back();
    }
    if (!s.empty() && s.back() == '.') {
      s.pop_back();
    }
  }

  if (s == "-0") {
    return "0";
  }
  return s;
}

struct SnapshotSchedule {
  std::size_t requested = 0;
  std::size_t adjusted = 0;
  std::size_t n_steps = 0;
  std::size_t interval_steps = 0;
};

struct SnapshotCollector {
  using Snapshot = SolutionSnapshot;

  SnapshotCollector(
      const SnapshotSchedule& schedule_,
      real_t initial_time,
      const vulpes::la::Vector& initial_solution)
      : schedule(schedule_) {
    vulpes::la::Vector u0(initial_solution.getLocAndGlobSize());
    u0.copy(initial_solution);
    snapshots.push_back({initial_time, std::move(u0)});
  }

  void captureIfDue(
      std::size_t step, real_t time, const vulpes::la::Vector& solution) {
    if (schedule.adjusted == 0 || schedule.interval_steps == 0) {
      return;
    }
    if (captured_during_integration >= schedule.adjusted) {
      return;
    }
    if (step % schedule.interval_steps != 0) {
      return;
    }

    vulpes::la::Vector snapshot(solution.getLocAndGlobSize());
    snapshot.copy(solution);
    snapshots.push_back({time, std::move(snapshot)});
    ++captured_during_integration;
  }

  void ensureFinal(
      real_t final_time, const vulpes::la::Vector& final_solution) {
    if (schedule.adjusted == 0 || schedule.interval_steps == 0) {
      return;
    }

    const real_t tol = 1e-12;
    if (!snapshots.empty() &&
        std::abs(snapshots.back().first - final_time) <= tol) {
      return;
    }

    vulpes::la::Vector snapshot(final_solution.getLocAndGlobSize());
    snapshot.copy(final_solution);
    snapshots.push_back({final_time, std::move(snapshot)});
    ++captured_during_integration;
  }

  const std::vector<Snapshot>& getSnapshots() const { return snapshots; }

  SnapshotSchedule schedule;
  std::size_t captured_during_integration = 0;
  std::vector<Snapshot> snapshots;
};

inline SnapshotSchedule adjustSnapshotSchedule(
    std::size_t requested_snapshots,
    std::size_t n_steps,
    bool warn_on_change = true) {
  SnapshotSchedule schedule;
  schedule.requested = requested_snapshots;
  schedule.n_steps = n_steps;

  std::size_t adjusted_snapshots = requested_snapshots;
  std::size_t interval_steps = 0;

  if (requested_snapshots == 0 || n_steps == 0) {
    adjusted_snapshots = 0;
    interval_steps = 0;
  } else {
    // Keep uniform spacing by using a single integer step interval, and choose
    // the interval nearest to the requested density.
    const real_t target_interval =
        static_cast<real_t>(n_steps) / static_cast<real_t>(requested_snapshots);
    interval_steps = static_cast<std::size_t>(
        std::max<real_t>(1.0, std::llround(target_interval)));
    adjusted_snapshots = n_steps / interval_steps;
  }

  schedule.adjusted = adjusted_snapshots;
  schedule.interval_steps = interval_steps;

  if (warn_on_change && adjusted_snapshots != requested_snapshots) {
    std::cout << "[warning] Requested num_snapshots=" << requested_snapshots
              << " is not compatible with n_steps=" << n_steps
              << " for exact requested count with uniform integer-step spacing."
              << std::endl;
    std::cout << "[warning] Adjusting num_snapshots to " << adjusted_snapshots
              << " using interval_steps=" << schedule.interval_steps
              << " (uniform spacing every " << schedule.interval_steps
              << " steps)." << std::endl;
  }

  return schedule;
}

// JSON Configuration Parser
inline json parseCmdOptions(int argc, char* argv[]) {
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

// Utilities

template <typename DofHandlerType>
inline vulpes::la::Vector multiplyEulerMatrixWithDofValues(
    const Eigen::MatrixXd& euler_matrix,
    const DofHandlerType& dof_handler,
    const vulpes::la::Vector& dof_values) {
  Eigen::Map<const Eigen::VectorXd> dof_eigen = dof_values.toEigenMap();
  Eigen::VectorXd result_eigen = euler_matrix * dof_eigen;

  std::cout << "\n=== Result of Euler Matrix * DOF Values (side-by-side) ==="
            << std::endl;
  Eigen::Map<const Eigen::VectorXd> dof_eigen_orig = dof_values.toEigenMap();
  std::cout << std::setw(8) << "Index" << std::setw(24) << "DOF Value"
            << std::setw(24) << "Result Value" << std::endl;
  for (Eigen::Index i = 0; i < result_eigen.size(); ++i) {
    std::cout << std::setw(8) << i << std::setw(24) << std::scientific
              << std::setprecision(6) << dof_eigen_orig(i) << std::setw(24)
              << std::scientific << std::setprecision(6) << result_eigen(i)
              << std::endl;
  }
  std::cout << "=== End Result ===\n" << std::endl;

  vulpes::la::Vector result_vec(dof_handler);
  std::vector<double> result_std(
      result_eigen.data(), result_eigen.data() + result_eigen.size());
  std::vector<PetscInt> indices(result_eigen.size());
  for (PetscInt i = 0; i < result_eigen.size(); ++i) {
    indices[i] = i;
  }
  result_vec.insertValues(
      result_std.data(), indices.data(), result_eigen.size(), INSERT_VALUES);
  result_vec.compress();
  return result_vec;
}

inline void printRk4StabilityDiagnostic(
    const vulpes::la::SparseMatrix& M,
    const vulpes::la::SparseMatrix& A,
    real_t dt) {
  const auto [n_loc, n_glob] = M.getMatrixSizes();
  (void)n_loc;

  if (n_glob > 128) {
    return;
  }

  const Eigen::MatrixXd M_dense = M.toEigenDense();
  const Eigen::MatrixXd A_dense = A.toEigenDense();

  Eigen::FullPivLU<Eigen::MatrixXd> lu_M(M_dense);
  if (!lu_M.isInvertible()) {
    std::cout
        << "[DEBUG-RK4] Skipping spectral check: mass matrix not invertible"
        << std::endl;
    return;
  }

  const Eigen::MatrixXd MinvA = lu_M.solve(A_dense);
  Eigen::ComplexEigenSolver<Eigen::MatrixXd> eig_solver(MinvA);
  if (eig_solver.info() != Eigen::Success) {
    std::cout
        << "[DEBUG-RK4] Skipping spectral check: eigenvalue computation failed"
        << std::endl;
    return;
  }

  const auto eigvals = eig_solver.eigenvalues();
  const Eigen::MatrixXd sym_A = 0.5 * (A_dense + A_dense.transpose());
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> sym_eig(sym_A);
  const bool sym_ok = (sym_eig.info() == Eigen::Success);
  const double max_sym_eig = sym_ok ? sym_eig.eigenvalues().maxCoeff()
                                    : std::numeric_limits<double>::quiet_NaN();

  auto rk4_max_amp = [&](double dt_eval) {
    double max_amp_local = 0.0;
    for (Eigen::Index i = 0; i < eigvals.size(); ++i) {
      const std::complex<double> z = dt_eval * eigvals(i);
      const std::complex<double> R = 1.0 + z + 0.5 * z * z +
                                     (1.0 / 6.0) * z * z * z +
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
  if (eigvals.size() > 0 && eig_solver.eigenvectors().cols() > 0) {
    const std::complex<double> lambda0 = eigvals(0);
    const Eigen::VectorXcd v0 = eig_solver.eigenvectors().col(0);
    const Eigen::VectorXcd MinvA_v0 = MinvA * v0;
    const Eigen::VectorXcd lambda_v0 = lambda0 * v0;
    const double residual = (MinvA_v0 - lambda_v0).norm();
    std::cout
        << "[DEBUG-RK4] Eigenpair verification: ||M^{-1}A*v - lambda*v|| = "
        << residual << std::endl;
  }
  std::cout << "[DEBUG-RK4] Re(lambda) range: [" << min_real << ", " << max_real
            << "]" << std::endl;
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

  if (n_pos_real > 0) {
    std::cout
        << "[DEBUG-RK4] WARNING: Re(lambda)>0 detected; linear growth exists"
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

real_t computeMeshDiameter(const CellManagerType& cellManager) {
  real_t h = 0.0;
  for (const auto& cell : cellManager.getCells()) {
    h = std::max(h, cell->diameter());
  }
  return h;
}

real_t computeMinMeshDiameter(const CellManagerType& cellManager) {
  real_t h_min = std::numeric_limits<real_t>::max();
  for (const auto& cell : cellManager.getCells()) {
    h_min = std::min(h_min, cell->diameter());
  }
  return h_min;
}

// ----------------------------------------------------------------------
// Export Functions
// ----------------------------------------------------------------------

// Author: Pedro Peixoto <ppeixoto@usp.br>

// Export solution snapshots as individual VTU files in one experiment directory
inline void exportSnapshots(
    const std::vector<SolutionSnapshot>& snapshots,
    const MeshType& mesh,
    const DGAssembly& dg_assembly,
    const vulpes::la::Vector& u_final,
    const vulpes::la::Vector& u_exact_final,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    std::size_t order,
    const std::string& experiment_name) {
  namespace postproc = vulpes::postprocessing;

  const std::filesystem::path output_dir =
      std::filesystem::path("output_vtk") / experiment_name;
  std::filesystem::create_directories(output_dir);
  const std::string mesh_label =
      buildOutputMeshLabel(mesh, mesh_kind, mesh_index);

  const auto& dof_handler = dg_assembly.getContext().dof_handler;
  const auto& cell_manager = dg_assembly.getContext().cell_manager;

  int max_time_ms = 0;
  for (const auto& snapshot : snapshots) {
    const int time_ms = static_cast<int>(std::llround(snapshot.first * 1000.0));
    if (time_ms > max_time_ms) {
      max_time_ms = time_ms;
    }
  }

  std::size_t time_digits = 4;
  int tmp = max_time_ms;
  while (tmp >= 10) {
    ++time_digits;
    tmp /= 10;
  }

  // Write one VTU file per snapshot with a fixed-width millisecond suffix.
  for (std::size_t i = 0; i < snapshots.size(); ++i) {
    const auto& [t, u_snapshot] = snapshots[i];
    const int time_ms = static_cast<int>(std::llround(t * 1000.0));

    std::ostringstream tss;
    tss << std::setw(static_cast<int>(time_digits)) << std::setfill('0')
        << time_ms;
    const std::string time_label = tss.str();

    vulpes::geometry::MeshExporterSubmesh exporter(mesh, 10);
    exporter.attachVertexData(
        "u", postproc::projectSolutionSubmesh(
                 exporter, dof_handler, cell_manager, u_snapshot));

    exporter.save((output_dir / ("advection_dg_p" + std::to_string(order) +
                                 "_" + mesh_label + "_t" + time_label + ".vtu"))
                      .string());

    // Export exact solution and error only at final time, with the same
    // final-time suffix used by snapshots.
    if (i + 1 == snapshots.size()) {
      vulpes::geometry::MeshExporterSubmesh exact_exporter(mesh, 10);
      exact_exporter.attachVertexData(
          "u_exact",
          postproc::projectSolutionSubmesh(
              exact_exporter, dof_handler, cell_manager, u_exact_final));
      exact_exporter.save(
          (output_dir / ("advection_dg_p" + std::to_string(order) + "_" +
                         mesh_label + "_u_exact_t" + time_label + ".vtu"))
              .string());

      vulpes::la::Vector u_error(dof_handler);
      u_error.copy(u_final);
      u_error.add(-1.0, u_exact_final);

      vulpes::geometry::MeshExporterSubmesh error_exporter(mesh, 10);
      error_exporter.attachVertexData(
          "error", postproc::projectSolutionSubmesh(
                       error_exporter, dof_handler, cell_manager, u_error));
      error_exporter.save(
          (output_dir / ("advection_dg_p" + std::to_string(order) + "_" +
                         mesh_label + "_error_t" + time_label + ".vtu"))
              .string());
    }
  }
}

// Export mesh reference
inline void exportMesh(
    const MeshType& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    const std::string& experiment_name) {
  const std::filesystem::path output_dir =
      std::filesystem::path("output_vtk") / experiment_name;
  std::filesystem::create_directories(output_dir);
  vulpes::geometry::MeshExporter mesh_exporter(mesh);
  const std::string mesh_label =
      buildOutputMeshLabel(mesh, mesh_kind, mesh_index);
  mesh_exporter.save((output_dir / ("mesh_" + mesh_label + ".vtu")).string());
}

// Export velocity field sampled on mesh vertices (cx = x-component,
// cy = y-component) for ParaView inspection.
inline void exportVelocityField(
    const MeshType& mesh,
    DGAssembly& dg_assembly,
    const AdvectionPhysics& physics,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    const std::string& experiment_name) {
  namespace postproc = vulpes::postprocessing;

  const std::filesystem::path output_dir =
      std::filesystem::path("output_vtk") / experiment_name;
  std::filesystem::create_directories(output_dir);

  const auto cx_velocity_expr = vulpes::fe::FeExpressionFunctionWrapper<dim>(
      [&physics](const auto& pt) { return physics.velocityAtPoint(pt)[0]; }, 0);
  const auto cy_velocity_expr = vulpes::fe::FeExpressionFunctionWrapper<dim>(
      [&physics](const auto& pt) { return physics.velocityAtPoint(pt)[1]; }, 0);

  const auto cx_velocity = dg_assembly.projectExpression(cx_velocity_expr);
  const auto cy_velocity = dg_assembly.projectExpression(cy_velocity_expr);

  const auto& dof_handler = dg_assembly.getContext().dof_handler;
  const auto& cell_manager = dg_assembly.getContext().cell_manager;

  vulpes::geometry::MeshExporterSubmesh exporter(mesh, 10);
  exporter.attachVertexData(
      "cx", postproc::projectSolutionSubmesh(
                exporter, dof_handler, cell_manager, cx_velocity));
  exporter.attachVertexData(
      "cy", postproc::projectSolutionSubmesh(
                exporter, dof_handler, cell_manager, cy_velocity));

  const std::string mesh_label =
      buildOutputMeshLabel(mesh, mesh_kind, mesh_index);
  exporter.save((output_dir / ("velocity_" + mesh_label + ".vtu")).string());
}

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_SCALAR_ADVECTION_UTILS_HPP_
