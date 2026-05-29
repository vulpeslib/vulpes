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

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RUNTIME_UTILITIES_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RUNTIME_UTILITIES_HPP_

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>

#include <nlohmann/json.hpp>

#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"

using json = nlohmann::json;
using real_t = double;
using index_t = int32_t;

namespace utilities {

using SolutionSnapshot = std::pair<real_t, vulpes::la::Vector>;

// ----------------------------------------------------------------------
// Input / Argument Utilities
// ----------------------------------------------------------------------

/**
 * @brief Parse runtime settings from a JSON file.
 * @param argc Program argument count.
 * @param argv Program argument vector.
 * @param default_filename Fallback JSON file path when no JSON arg is passed.
 * @return Parsed settings, or empty JSON if the file cannot be opened.
 */
inline json parseCmdOptions(
    int argc,
    char* argv[],
    const std::string& default_filename = "./parameters.json") {
  std::string filename = default_filename;
  if (argc > 1 && std::string(argv[1]).find(".json") != std::string::npos) {
    filename = std::string(argv[1]);
  }

  std::cout << "Attempting to read settings from: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    std::cout << "WARNING: cannot open parameters file " << filename << std::endl;
    return json();  // Return empty JSON
  }

  json settings = json::parse(f);
  std::cout << "Successfully loaded settings from " << filename << std::endl;
  return settings;
}

// ----------------------------------------------------------------------
// Mesh Utilities
// ----------------------------------------------------------------------

template <typename MeshType>
/**
 * @brief Build a stable mesh label used in output file names.
 * @tparam MeshType Mesh class exposing metadata.
 * @param mesh Mesh instance.
 * @param mesh_kind Mesh kind string from configuration.
 * @param mesh_index Mesh index used for generic labels.
 * @return Human-readable mesh label.
 */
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

template <typename CellManagerType>
/**
 * @brief Compute the maximum cell diameter in the mesh.
 * @tparam CellManagerType Cell manager type.
 * @param cellManager Cell manager containing mesh cells.
 * @return Maximum cell diameter.
 */
inline real_t computeMeshDiameter(const CellManagerType& cellManager) {
  real_t h = 0.0;
  for (const auto& cell : cellManager.getCells()) {
    h = std::max(h, cell->diameter());
  }
  return h;
}

template <typename CellManagerType>
/**
 * @brief Compute the minimum cell diameter in the mesh.
 * @tparam CellManagerType Cell manager type.
 * @param cellManager Cell manager containing mesh cells.
 * @return Minimum cell diameter.
 */
inline real_t computeMinMeshDiameter(const CellManagerType& cellManager) {
  real_t h_min = std::numeric_limits<real_t>::max();
  for (const auto& cell : cellManager.getCells()) {
    h_min = std::min(h_min, cell->diameter());
  }
  return h_min;
}

// ----------------------------------------------------------------------
// Output Utilities
// ----------------------------------------------------------------------

/**
 * @brief Format a real value as a compact path-safe token.
 * @param value Value to format.
 * @param precision Number of decimal digits before trailing-zero trimming.
 * @return Compact decimal string.
 */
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

/**
 * @brief Print convergence errors and estimated orders in tabular form.
 * @param h_vec Mesh sizes.
 * @param l2_errors L2 errors.
 * @param l2_errors_integral Integral L2 errors.
 * @param dg_errors DG errors.
 */
inline void printConvergenceAnalysis(
    const std::vector<double>& h_vec,
    const std::vector<double>& l2_errors,
    const std::vector<double>& l2_errors_integral,
    const std::vector<double>& dg_errors) {
  const auto l2_conv_orders =
      vulpes::postprocessing::computeOrder(l2_errors, h_vec);
  const auto l2_conv_orders_integral =
      vulpes::postprocessing::computeOrder(l2_errors_integral, h_vec);
  const auto dg_conv_orders =
      vulpes::postprocessing::computeOrder(dg_errors, h_vec);

  std::cout << "\n========== Convergence Analysis ==========" << std::endl;
  std::cout << std::setw(12) << "dx" << std::setw(15) << "L2 Error"
            << std::setw(10) << "L2 Ord" << std::setw(15) << "L2 Error Int"
            << std::setw(10) << "L2I Ord" << std::setw(15) << "DG Error"
            << std::setw(10) << "DG Ord" << std::endl;
  std::cout << std::string(87, '-') << std::endl;

  for (std::size_t i = 0; i < h_vec.size(); i++) {
    std::cout << std::scientific << std::setprecision(3) << std::setw(12)
              << h_vec[i] << std::setw(15) << l2_errors[i];
    if (i == 0) {
      std::cout << std::setw(10) << "---";
    } else {
      std::cout << std::fixed << std::setprecision(2) << std::setw(10)
                << l2_conv_orders[i - 1];
    }
    std::cout << std::scientific << std::setprecision(3) << std::setw(15)
              << l2_errors_integral[i];
    if (i == 0) {
      std::cout << std::setw(10) << "---";
    } else {
      std::cout << std::fixed << std::setprecision(2) << std::setw(10)
                << l2_conv_orders_integral[i - 1];
    }
    std::cout << std::scientific << std::setprecision(3) << std::setw(15)
              << dg_errors[i];
    if (i == 0) {
      std::cout << std::setw(10) << "---";
    } else {
      std::cout << std::fixed << std::setprecision(2) << std::setw(10)
                << dg_conv_orders[i - 1];
    }
    std::cout << std::endl;
  }
}

// ----------------------------------------------------------------------
// Time-Stepping / Snapshot Utilities
// ----------------------------------------------------------------------

/**
 * @brief Helper that decides and prints periodic time-integration progress.
 */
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

/**
 * @brief Snapshot scheduling info derived from requested count and step count.
 */
struct SnapshotSchedule {
  std::size_t requested = 0;
  std::size_t adjusted = 0;
  std::size_t n_steps = 0;
  std::size_t interval_steps = 0;
};

/**
 * @brief Time-step size and number of steps used by an integration run.
 */
struct TimestepInfo {
  real_t dt;
  int32_t n_steps;
};

/**
 * @brief Compute dt and step count from a CFL policy for explicit DG schemes.
 * @param CFL Target CFL number.
 * @param mesh_diameter Characteristic mesh size.
 * @param velocity_magnitude Characteristic velocity magnitude.
 * @param final_time Final simulation time.
 * @param polynomial_order DG polynomial order.
 * @return Time step info with adjusted dt and integer n_steps.
 */
inline TimestepInfo calculateTimestepByCFL(
    real_t CFL,
    real_t mesh_diameter,
    real_t velocity_magnitude,
    real_t final_time,
    std::size_t polynomial_order = 0) {
  const real_t dg_cfl_factor = static_cast<real_t>(2 * polynomial_order + 1);
  const real_t dt_target =
      (velocity_magnitude > 1e-14)
          ? CFL * mesh_diameter / (velocity_magnitude * dg_cfl_factor)
          : CFL * mesh_diameter / dg_cfl_factor;

  const real_t raw_steps = final_time / dt_target;
  auto n_steps = static_cast<int32_t>(2 * std::llround(raw_steps / 2.0));
  n_steps = std::max<int32_t>(1, n_steps);

  const real_t dt = final_time / n_steps;
  return TimestepInfo{dt, n_steps};
}

/**
 * @brief Collector for uniformly scheduled solution snapshots.
 */
struct SnapshotCollector {
  using Snapshot = SolutionSnapshot;

  SnapshotCollector(
      const SnapshotSchedule& schedule_,
      real_t initial_time,
      const vulpes::la::Vector& initial_solution)
      : schedule(schedule_) {
    snapshots.push_back({initial_time, vulpes::la::Vector(initial_solution)});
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

    snapshots.push_back({time, vulpes::la::Vector(solution)});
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

    snapshots.push_back({final_time, vulpes::la::Vector(final_solution)});
    ++captured_during_integration;
  }

  const std::vector<Snapshot>& getSnapshots() const { return snapshots; }

  SnapshotSchedule schedule;
  std::size_t captured_during_integration = 0;
  std::vector<Snapshot> snapshots;
};

/**
 * @brief Adjust snapshot count to a uniform integer-step schedule.
 * @param requested_snapshots Requested number of snapshots.
 * @param n_steps Total number of integration steps.
 * @param warn_on_change Print warning when adjustment is required.
 * @return Final schedule used for snapshot capture.
 */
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

// ----------------------------------------------------------------------
// Export Functions
// ----------------------------------------------------------------------

/**
 * @brief Attach scalar or blocked vector components as vertex fields.
 * @tparam ExporterType Mesh exporter type.
 * @tparam DofHandlerType DoF handler type.
 * @tparam CellManagerType Cell manager type.
 * @param exporter Target exporter.
 * @param vec Scalar or blocked vector to project.
 * @param dof_handler DoF handler for projection.
 * @param cell_manager Cell manager for projection.
 * @param base_name Base field name; suffixes are appended for blocked vectors.
 */
template <
    typename ExporterType,
    typename DofHandlerType,
    typename CellManagerType>
inline void attachComponentFields(
    ExporterType& exporter,
    const vulpes::la::Vector& vec,
    const DofHandlerType& dof_handler,
    const CellManagerType& cell_manager,
    const std::string& base_name) {
  namespace postproc = vulpes::postprocessing;
  const PetscInt bs = vec.getBlockSize();
  if (bs == 1) {
    exporter.attachVertexData(
        base_name, postproc::projectSolutionSubmesh(
                       exporter, dof_handler, cell_manager, vec));
  } else {
    for (PetscInt f = 0; f < bs; ++f) {
      const auto comp = vulpes::la::extractComponent(
          vec, dof_handler, static_cast<std::size_t>(f));
      exporter.attachVertexData(
          base_name + "_" + std::to_string(f),
          postproc::projectSolutionSubmesh(
              exporter, dof_handler, cell_manager, comp));
    }
  }
}

template <typename MeshType, typename DGAssemblyType>
/**
 * @brief Export solution snapshots and final exact/error fields to VTU files.
 * @tparam MeshType Mesh type.
 * @tparam DGAssemblyType DG assembly type.
 * @param snapshots Time-stamped solution snapshots.
 * @param mesh Mesh used for export.
 * @param dg_assembly DG assembly providing projection context.
 * @param u_final Final numerical solution.
 * @param u_exact_final Final exact/reference solution.
 * @param mesh_kind Mesh kind label.
 * @param mesh_index Mesh index label.
 * @param order Polynomial order label.
 * @param experiment_name Output directory suffix.
 * @param output_prefix Output filename prefix.
 */
inline void exportSnapshots(
    const std::vector<SolutionSnapshot>& snapshots,
    const MeshType& mesh,
    const DGAssemblyType& dg_assembly,
    const vulpes::la::Vector& u_final,
    const vulpes::la::Vector& u_exact_final,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    std::size_t order,
    const std::string& experiment_name,
    const std::string& output_prefix = "solution_dg",
    const std::string& output_path = "output") {
  const std::filesystem::path output_dir =
      std::filesystem::path(output_path) / experiment_name;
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
    attachComponentFields(
        exporter, u_snapshot, dof_handler, cell_manager, "huv");

    std::string file =
        (output_dir / (output_prefix + "_p" + std::to_string(order) + "_" +
                       mesh_label + "_t" + time_label + ".vtu"))
            .string();
    exporter.save(file);
    std::cout << " Exported snapshot at t=" << t << " to " << file << std::endl;
  }

  const real_t final_time = snapshots.back().first;

  // Export exact solution and error only at final time, with the same
  // final-time suffix used by snapshots.
  const int time_ms = static_cast<int>(std::llround(final_time * 1000.0));
  std::ostringstream tss; 
  tss << std::setw(static_cast<int>(time_digits)) << std::setfill('0')
      << time_ms;
  const std::string time_label = tss.str();
  
  vulpes::geometry::MeshExporterSubmesh exact_exporter(mesh, 10);
  attachComponentFields(
      exact_exporter, u_exact_final, dof_handler, cell_manager, "huv_exact");
  std::string file = (output_dir / (output_prefix + "_p" + std::to_string(order) + "_" +
                         mesh_label + "_u_exact_t" + time_label + ".vtu"))
             .string();
  exact_exporter.save(file);
  std::cout << " Exported final exact solution at t=" << snapshots.back().first
            << " to " << file << std::endl;

  // Construct u_error with the same block size as u_final so that
  // VecCopy works for both scalar (NFields=1) and blocked (NFields>1)
  // vectors.
  const auto u_bs = static_cast<std::size_t>(u_final.getBlockSize());
  vulpes::la::Vector u_error(dof_handler, u_bs);
  u_error.copy(u_final);
  u_error.add(-1.0, u_exact_final);

  vulpes::geometry::MeshExporterSubmesh error_exporter(mesh, 10);
  attachComponentFields(
      error_exporter, u_error, dof_handler, cell_manager, "huv_error");
  file = (output_dir / (output_prefix + "_p" + std::to_string(order) + "_" +
                         mesh_label + "_error_t" + time_label + ".vtu"))
             .string();
  error_exporter.save(file);
  std::cout << " Exported final error at t=" << snapshots.back().first
            << " to " << file << std::endl;
}

template <typename MeshType>
/**
 * @brief Export the mesh geometry as a VTU file.
 * @tparam MeshType Mesh type.
 * @param mesh Mesh instance.
 * @param mesh_kind Mesh kind label.
 * @param mesh_index Mesh index label.
 * @param experiment_name Output directory suffix.
 */
inline void exportMesh(
    const MeshType& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    const std::string& experiment_name,
    const std::string& output_path = "output") {
  const std::filesystem::path output_dir =
      std::filesystem::path(output_path) / experiment_name;
  std::filesystem::create_directories(output_dir);
  vulpes::geometry::MeshExporter mesh_exporter(mesh);
  const std::string mesh_label =
      buildOutputMeshLabel(mesh, mesh_kind, mesh_index);
  std::string file = (output_dir / ("mesh_" + mesh_label + ".vtu")).string();
  mesh_exporter.save(file);
  std::cout << " Exported mesh to " << file << std::endl;
}

/**
 * @brief Export projected velocity components (cx, cy) to a VTU file.
 * @tparam MeshType Mesh type.
 * @tparam DGAssemblyType DG assembly type.
 * @tparam PhysicsType Physics type exposing velocityAtPoint().
 * @param mesh Mesh instance.
 * @param dg_assembly DG assembly used for projection.
 * @param physics Physics object with velocity field definition.
 * @param mesh_kind Mesh kind label.
 * @param mesh_index Mesh index label.
 * @param experiment_name Output directory suffix.
 */
template <typename MeshType, typename DGAssemblyType, typename PhysicsType>
inline void exportVelocityFieldWithProjection(
    const MeshType& mesh,
    DGAssemblyType& dg_assembly,
    const PhysicsType& physics,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    const std::string& experiment_name,
    const std::string& output_path = "output") {
  namespace postproc = vulpes::postprocessing;
  constexpr std::size_t dim = static_cast<std::size_t>(MeshType::self_dim);

  const std::filesystem::path output_dir =
      std::filesystem::path(output_path) / experiment_name;
  std::filesystem::create_directories(output_dir);

  const auto cx_velocity_expr = vulpes::fe::FeExpressionFunctionWrapper<dim>(
      [&physics](const auto& pt) { return physics.velocityAtPoint(pt)[0]; }, 0);
  const auto cy_velocity_expr = vulpes::fe::FeExpressionFunctionWrapper<dim>(
      [&physics](const auto& pt) { return physics.velocityAtPoint(pt)[1]; }, 0);

  auto& context = dg_assembly.getContext();
  const auto cx_velocity = vulpes::assemble::dg::l2ProjectExpressionScalar(
      dg_assembly.getMesh(), context.cell_manager, context.dof_handler,
      context.fe_space, cx_velocity_expr, dg_assembly.massMatrix(), 0);
  const auto cy_velocity = vulpes::assemble::dg::l2ProjectExpressionScalar(
      dg_assembly.getMesh(), context.cell_manager, context.dof_handler,
      context.fe_space, cy_velocity_expr, dg_assembly.massMatrix(), 0);

  const auto& dof_handler = context.dof_handler;
  const auto& cell_manager = context.cell_manager;

  vulpes::geometry::MeshExporterSubmesh exporter(mesh, 10);
  exporter.attachVertexData(
      "cx", postproc::projectSolutionSubmesh(
                exporter, dof_handler, cell_manager, cx_velocity));
  exporter.attachVertexData(
      "cy", postproc::projectSolutionSubmesh(
                exporter, dof_handler, cell_manager, cy_velocity));

  const std::string mesh_label =
      buildOutputMeshLabel(mesh, mesh_kind, mesh_index);
  std::string file = (output_dir / ("velocity_" + mesh_label + ".vtu")).string();
  exporter.save(file);
  std::cout << " Exported velocity field to " << file << std::endl;
}

/**
 * @brief Print a standardized run header summarizing physics, mesh, and time
 * configuration. Call once at the top of solve(), before assembly.
 */
template <typename PhysicsType, typename DGConfigType, typename TimeConfigType>
inline void printRunHeader(
    const PhysicsType& physics,
    const DGConfigType& dg_config,
    const TimeConfigType& time_config) {
  std::cout << "\n=== Shallow Water DG Solver ===" << std::endl;
  std::cout << "Benchmark: " << physics.benchmarkName() << std::endl;
  std::cout << "Initial condition: " << physics.initialConditionString()
            << std::endl;
  std::cout << "Equation set: " << physics.equationSet() << std::endl;
  std::cout << "SWE params: g=" << physics.gravity()
            << ", h0=" << physics.depthConst()
            << ", c_wave=" << physics.waveSpeed() << std::endl;
  std::cout << "Background velocity: (" << physics.velocityX() << ", "
            << physics.velocityY() << ")" << std::endl;
  std::cout << "Polynomial order: " << dg_config.pol_order << std::endl;
  std::cout << "Mesh kind: " << dg_config.mesh_kind
            << ", index: " << dg_config.mesh_index << std::endl;
  std::cout << "T_final: " << time_config.final_time
            << ", CFL: " << time_config.CFL << std::endl;
}

/**
 * @brief Export snapshots, mesh geometry, and projected velocity field for one
 * run. Wraps the three individual export calls that always travel together.
 */
template <
    typename SnapshotList,
    typename MeshType,
    typename DGAssemblyType,
    typename PhysicsType,
    typename DGConfigType>
inline void exportRun(
    const SnapshotList& snapshots,
    const MeshType& mesh,
    DGAssemblyType& dg_assembly,
    const PhysicsType& physics,
    const vulpes::la::Vector& u_final,
    const vulpes::la::Vector& u_exact_final,
    const DGConfigType& dg_config,
    const std::string& experiment_name) {
  std::cout << "Exporting " << snapshots.size()
            << " snapshots to " << dg_config.output_path << "/"
            << experiment_name << "/ ..." << std::endl;
  exportSnapshots(
      snapshots, mesh, dg_assembly, u_final, u_exact_final,
      dg_config.mesh_kind, dg_config.mesh_index, dg_config.pol_order,
      experiment_name, "solution_dg", dg_config.output_path);
  exportMesh(
      mesh, dg_config.mesh_kind, dg_config.mesh_index, experiment_name,
      dg_config.output_path);
  exportVelocityFieldWithProjection(
      mesh, dg_assembly, physics, dg_config.mesh_kind, dg_config.mesh_index,
      experiment_name, dg_config.output_path);
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RUNTIME_UTILITIES_HPP_
