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

#include <mathpresso/mathpresso.h>
#include <mpi.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Eigenvalues>

#include <nlohmann/json.hpp>

#include "swe_constants.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/expression_parser.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

using json = nlohmann::json;
using real_t = double;
using index_t = int32_t;

namespace utilities {

/// Preconditioner for all block-diagonal mass-matrix solves.
/// Parallel: BlockJacobi, exact for block-diagonal DG mass matrices (ILU(0) of
/// each rank's block is its LU) and free of communication. Serial: LU.
template <typename MeshType>
constexpr vulpes::la::LinearSolver::PrecondType massMatrixPC() {
  if constexpr (!MeshType::parallel()) {
    return vulpes::la::LinearSolver::LU;
  }
  return vulpes::la::LinearSolver::BlockJacobi;
}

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

  pcout << "Attempting to read settings from: " << filename << std::endl;

  std::ifstream f(filename);
  if (!f) {
    pcout << "WARNING: cannot open parameters file " << filename << std::endl;
    return json();  // Return empty JSON
  }

  json settings = json::parse(f);
  pcout << "Successfully loaded settings from " << filename << std::endl;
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
 * @param mesh_path mesh_path from configuration; for mesh_kind="custom" its
 *     stem (the .vtu file's or .txt list's basename without extension)
 *     is used as the label so different custom mesh sources don't collide
 *     in the output directory name.
 * @return Human-readable mesh label.
 */
inline std::string buildOutputMeshLabel(
    const MeshType& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    const std::string& mesh_path = "") {
  if (mesh_kind == "custom" && !mesh_path.empty()) {
    const std::string stem = std::filesystem::path(mesh_path).stem().string();
    return stem + "_" + std::to_string(mesh_index);
  }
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
    if (cell) {
      h = std::max(h, cell->diameter());
    }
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
    if (cell) {
      h_min = std::min(h_min, cell->diameter());
    }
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
  auto renderFixed = [](real_t v, int prec) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    std::string s = oss.str();
    // Keep path strings compact: remove trailing zeros and dangling dot.
    if (s.find('.') != std::string::npos) {
      while (!s.empty() && s.back() == '0') {
        s.pop_back();
      }
      if (!s.empty() && s.back() == '.') {
        s.pop_back();
      }
    }
    return s;
  };

  std::string s = renderFixed(value, precision);

  // A genuinely non-zero value can still round to "0"/"-0" at fixed-point
  // precision (e.g. a Coriolis parameter ~1e-4 with precision=3), which is
  // indistinguishable from an actual zero and silently loses information.
  // Fall back to significant-digit formatting so it stays distinguishable.
  if ((s == "0" || s == "-0") && value != 0.0) {
    std::ostringstream oss;
    oss << std::defaultfloat << std::setprecision(precision) << value;
    s = oss.str();
    return s;
  }

  if (s == "-0") {
    return "0";
  }
  return s;
}

/**
 * @brief Portable 64-bit FNV-1a hash of a string, as lowercase hex truncated
 *   to hex_digits characters.
 *
 * Used to fingerprint the full run settings so two runs whose output name
 * would otherwise collide (e.g. a parameter not currently encoded in the
 * name differs) still land in distinct directories. std::hash is
 * deliberately avoided: its exact algorithm is implementation-defined, so
 * the same settings could hash differently across compilers/platforms.
 */
inline std::string shortHashHex(const std::string& s, int hex_digits = 8) {
  std::uint64_t h = 0xcbf29ce484222325ULL;  // FNV offset basis
  for (unsigned char c : s) {
    h ^= c;
    h *= 0x100000001b3ULL;  // FNV prime
  }
  std::ostringstream oss;
  oss << std::hex << std::setfill('0') << std::setw(16) << h;
  std::string full = oss.str();
  hex_digits = std::clamp(hex_digits, 1, 16);
  return full.substr(0, static_cast<std::size_t>(hex_digits));
}

/**
 * @brief Build the full SWE run name shared by every output-naming call
 *   site (single-run export, MPI and non-MPI convergence summaries), so the
 *   two convergence code paths cannot drift out of sync with each other.
 * @param equation_set physics.equationSet() ("nonlinear_swe"/"linear_swe");
 *   its trailing "_swe" is stripped here to avoid "swe_nonlinear_swe_...".
 * @param initial_condition physics.initialConditionString().
 * @param params_string physics.parametersString().
 * @param pol_order DG polynomial order.
 * @param mesh_label_or_kind Resolved per-level mesh label for a single run,
 *   or the raw mesh_kind for a convergence summary spanning many levels.
 * @param final_time Final simulation time.
 * @param settings Full run configuration, hashed (not printed) to give the
 *   name a collision-resistant suffix.
 * @param dt_opt Timestep; omitted (std::nullopt) for convergence summaries,
 *   which span multiple mesh levels/dt values.
 */
inline std::string buildSweRunName(
    const std::string& equation_set,
    const std::string& initial_condition,
    const std::string& params_string,
    std::size_t pol_order,
    const std::string& mesh_label_or_kind,
    real_t final_time,
    const json& settings,
    std::optional<real_t> dt_opt = std::nullopt) {
  std::string eq = equation_set;
  static constexpr std::string_view kSweSuffix = "_swe";
  if (eq.size() > kSweSuffix.size() &&
      eq.compare(
          eq.size() - kSweSuffix.size(), kSweSuffix.size(), kSweSuffix) == 0) {
    eq.resize(eq.size() - kSweSuffix.size());
  }

  std::string name = "swe_" + eq + "_" + initial_condition + "_" +
                     params_string + "_dg_p" + std::to_string(pol_order) + "_" +
                     mesh_label_or_kind;
  if (dt_opt.has_value()) {
    name += "_dt" + formatRealForPath(*dt_opt, 6);
  }
  name += "_tf" + formatRealForPath(final_time, 3);
  name += "_id" + shortHashHex(settings.dump());
  return name;
}

/**
 * @brief Print convergence errors and estimated orders in tabular form for an
 *        arbitrary set of named error series, and save results to CSV.
 * @param h_vec Mesh sizes (one per refinement level).
 * @param series Named error series (e.g. one per field plus a global column);
 *               each inner vector holds one error value per level.
 * @param output_path Directory where the CSV is written.
 * @param conv_name Base name for the CSV file (no extension).
 */
inline void printConvergenceAnalysis(
    const std::vector<double>& h_vec,
    const std::vector<std::pair<std::string, std::vector<double>>>& series,
    const std::string& output_path,
    const std::string& conv_name) {
  vulpes::postprocessing::printConvergenceTable(
      h_vec, series, output_path, conv_name + "_convergence");
}

/**
 * @brief Build named L2 convergence series from per-level error metrics: the
 *        total error (L2_<field>, L2_global) followed by the evolution error
 *        (L2_evolution_<field>, L2_evolution_global).
 * @param metrics One metrics struct per refinement level, with errL2_by_field,
 *        errL2_integral, errL2_evolution_by_field and errL2.
 * @param field_names Field labels (e.g. {"h","u","v"}).
 */
template <typename MetricsType>
inline std::vector<std::pair<std::string, std::vector<double>>>
makeFieldErrorSeries(
    const std::vector<MetricsType>& metrics,
    const std::vector<std::string>& field_names) {
  std::vector<std::pair<std::string, std::vector<double>>> series;
  series.reserve(2 * field_names.size() + 2);
  const auto add = [&](const std::string& name, auto&& value_of) {
    std::vector<double> values;
    values.reserve(metrics.size());
    for (const auto& m : metrics) {
      values.push_back(value_of(m));
    }
    series.push_back({name, std::move(values)});
  };
  for (std::size_t f = 0; f < field_names.size(); ++f) {
    add("L2_" + field_names[f],
        [f](const MetricsType& m) { return m.errL2_by_field[f]; });
  }
  add("L2_global", [](const MetricsType& m) { return m.errL2_integral; });
  for (std::size_t f = 0; f < field_names.size(); ++f) {
    add("L2_evolution_" + field_names[f],
        [f](const MetricsType& m) { return m.errL2_evolution_by_field[f]; });
  }
  add("L2_evolution_global", [](const MetricsType& m) { return m.errL2; });
  return series;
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

    pcout << "  [evolution] step " << step << "/" << total_steps << " ("
          << std::fixed << std::setprecision(1) << progress << "%), t=" << time
          << std::endl;

    std::cout.flags(old_flags);
    std::cout.precision(old_prec);
  }

  std::size_t total_steps;
  std::size_t stride;
};

/**
 * @brief Largest stable time step of the CFL policy for explicit DG schemes.
 * @param CFL Target CFL number.
 * @param mesh_diameter Characteristic mesh size.
 * @param velocity_magnitude Characteristic velocity magnitude.
 * @param polynomial_order DG polynomial order.
 */
inline real_t cflTimestep(
    real_t CFL,
    real_t mesh_diameter,
    real_t velocity_magnitude,
    std::size_t polynomial_order = 0) {
  const real_t dg_cfl_factor = static_cast<real_t>(2 * polynomial_order + 1);
  return (velocity_magnitude > 1e-14)
             ? CFL * mesh_diameter / (velocity_magnitude * dg_cfl_factor)
             : CFL * mesh_diameter / dg_cfl_factor;
}

// A time ratio within this relative distance of an integer counts as that
// integer (absorbs round-off in T_final / dt and the interval ratios).
constexpr real_t kIntegerRatioTolerance = 1e-9;

/**
 * @brief Time step and output steps of a run.
 *
 * dt = D / ceil(D / dt_cfl) with D = min(diagnostics interval, final_time), so
 * dt never exceeds dt_cfl and diagnostics fall exactly on multiples of D.
 * Snapshots come every snapshot_steps steps, a multiple of diagnostics_steps.
 * The last step ends at final_time (shortened when final_time is not a
 * multiple of dt) and always gets a diagnostics row and a snapshot.
 */
struct OutputSchedule {
  real_t dt = 0.0;
  real_t final_time = 0.0;
  real_t diagnostics_interval = 0.0;
  std::size_t n_steps = 0;
  std::size_t diagnostics_steps = 0;
  std::size_t snapshot_steps = 0;

  bool isDiagnosticsStep(std::size_t step) const {
    return step % diagnostics_steps == 0 || step == n_steps;
  }

  bool isSnapshotStep(std::size_t step) const {
    return step % snapshot_steps == 0 || step == n_steps;
  }

  /// Exact time at the end of a diagnostics step.
  real_t outputTime(std::size_t step) const {
    return (step == n_steps) ? final_time
                             : static_cast<real_t>(step / diagnostics_steps) *
                                   diagnostics_interval;
  }

  real_t lastStepSize() const {
    return final_time - static_cast<real_t>(n_steps - 1) * dt;
  }
};

/**
 * @brief Build the time step and output schedule of a run.
 * @param dt_cfl Largest stable step (cflTimestep).
 * @param final_time Final simulation time [s].
 * @param diagnostics_interval Time between diagnostics rows [s].
 * @param snapshot_interval Time between snapshots [s]; rounded to a multiple
 *   of diagnostics_interval, with a warning when that changes it.
 */
inline OutputSchedule buildOutputSchedule(
    real_t dt_cfl,
    real_t final_time,
    real_t diagnostics_interval,
    real_t snapshot_interval) {
  if (!(std::isfinite(dt_cfl) && dt_cfl > 0.0 && std::isfinite(final_time) &&
        final_time > 0.0 && std::isfinite(diagnostics_interval) &&
        diagnostics_interval > 0.0 && std::isfinite(snapshot_interval) &&
        snapshot_interval > 0.0)) {
    throw std::invalid_argument(
        "dt_cfl, T_final, diagnostics_interval and snapshot_interval must be "
        "finite and positive");
  }

  const real_t snapshot_ratio = snapshot_interval / diagnostics_interval;
  const auto snapshot_multiple = static_cast<std::size_t>(
      std::max<int64_t>(1, std::llround(snapshot_ratio)));
  if (std::abs(snapshot_ratio - static_cast<real_t>(snapshot_multiple)) >
      kIntegerRatioTolerance * snapshot_ratio) {
    pcout << "[warning] snapshot_interval=" << snapshot_interval
          << " is not a multiple of diagnostics_interval="
          << diagnostics_interval << "; using "
          << static_cast<real_t>(snapshot_multiple) * diagnostics_interval
          << "." << std::endl;
  }

  OutputSchedule schedule;
  schedule.final_time = final_time;
  schedule.diagnostics_interval = std::min(diagnostics_interval, final_time);
  schedule.diagnostics_steps = static_cast<std::size_t>(
      std::ceil(schedule.diagnostics_interval / dt_cfl));
  schedule.dt = schedule.diagnostics_interval /
                static_cast<real_t>(schedule.diagnostics_steps);
  schedule.snapshot_steps = snapshot_multiple * schedule.diagnostics_steps;
  const real_t step_ratio = final_time / schedule.dt;
  schedule.n_steps = static_cast<std::size_t>(
      std::ceil(step_ratio - kIntegerRatioTolerance * step_ratio));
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
    const std::string& base_name,
    const std::vector<std::string>& field_names = {}) {
  namespace postproc = vulpes::postprocessing;
  const PetscInt bs = vec.getBlockSize();
  if (bs == 1) {
    exporter.attachVertexData(
        base_name, postproc::projectSolutionSubmesh(
                       exporter, dof_handler, cell_manager, vec));
  } else {
    for (PetscInt f = 0; f < bs; ++f) {
      const std::string name =
          (static_cast<std::size_t>(f) < field_names.size())
              ? base_name + "_" + field_names[static_cast<std::size_t>(f)]
              : base_name + "_" + std::to_string(f);
      const auto comp = vulpes::la::extractComponent(
          vec, dof_handler, static_cast<std::size_t>(f));
      exporter.attachVertexData(
          name, postproc::projectSolutionSubmesh(
                    exporter, dof_handler, cell_manager, comp));
    }
  }
}

inline void saveParameters(
    const nlohmann::json& settings,
    const std::string& experiment_name,
    const std::string& output_path = "output") {
  const std::filesystem::path output_dir =
      std::filesystem::path(output_path) / experiment_name;
  std::filesystem::create_directories(output_dir);
  const std::filesystem::path param_file = output_dir / "parameters.json";
  std::ofstream f(param_file);
  f << settings.dump(2) << "\n";
  pcout << " Saved parameters to " << param_file.string() << std::endl;
}

/**
 * @brief Strips dots from a name for use in a VTK output filename.
 *
 * vtkXMLPUnstructuredGridWriter derives each piece file's name by
 * truncating the .pvtu filename at its first dot, so a stem with dots
 * (e.g. from a stabilization or dt value) collapses distinct snapshots
 * onto the same piece files.
 */
inline std::string vtkSafeStem(const std::string& name) {
  std::string safe = name;
  std::replace(safe.begin(), safe.end(), '.', 'p');
  return safe;
}

/**
 * @brief Write a ParaView .pvd collection of (time, file) entries. The file is
 *   replaced by a rename, so a reader never sees a partial collection.
 */
inline void writePvdCollection(
    const std::filesystem::path& pvd_path,
    const std::vector<std::pair<real_t, std::string>>& entries) {
  std::filesystem::path tmp_path = pvd_path;
  tmp_path += ".tmp";
  {
    std::ofstream pvd(tmp_path);
    pvd << "<?xml version=\"1.0\"?>\n"
        << "<VTKFile type=\"Collection\" version=\"0.1\""
           " byte_order=\"LittleEndian\">\n"
        << "  <Collection>\n";
    for (const auto& [t, name] : entries) {
      pvd << "    <DataSet timestep=\"" << t
          << "\" group=\"\" part=\"0\" file=\"" << name << "\"/>\n";
    }
    pvd << "  </Collection>\n</VTKFile>\n";
  }
  std::filesystem::rename(tmp_path, pvd_path);
}

template <typename MeshType, typename DGAssemblyType>
/**
 * @brief Writes the VTU output of a run as it is produced.
 *
 * Each snapshot writes the solution (sol) and the vorticity, potential
 * vorticity and kinetic energy (diag) files, and rewrites the sol and diag
 * .pvd collections, so they are valid whenever the run stops. The exact
 * solution and the error are written once, at the final time.
 *
 * File names are <experiment_name>_<series>_t<ms>.vtu (.pvtu in parallel),
 * with the time in milliseconds padded to the width of final_time.
 * Vorticity (zeta = d_x v - d_y u) is a full-order DG field computed via the
 * weak gradient projection. PV = (zeta+f)/h (h total depth) and
 * KE = (1/2)(u^2+v^2) are evaluated pointwise at the visualization submesh
 * vertices.
 */
class SnapshotWriter {
 public:
  /**
   * @param mesh Mesh used for export.
   * @param dg_assembly DG assembly (non-const: computeVorticity updates its
   *   solver).
   * @param experiment_name Output directory and filename prefix; already
   *   encodes mesh/order, so every exported file stays unambiguous even if
   *   copied out of its directory.
   * @param output_path Output root directory.
   * @param final_time Final simulation time, which sets the time label width.
   */
  SnapshotWriter(
      const MeshType& mesh,
      DGAssemblyType& dg_assembly,
      const std::string& experiment_name,
      const std::string& output_path,
      real_t final_time)
      : m_mesh(mesh),
        m_dg_assembly(dg_assembly),
        m_output_dir(std::filesystem::path(output_path) / experiment_name),
        // MeshExporterSubmesh::save() only produces true parallel output (one
        // rank-0 .pvtu summary + one .vtu piece per rank) when given a .pvtu
        // filename; a .vtu filename in parallel would make every rank race to
        // write the same file.
        m_ext(MeshType::parallel() ? ".pvtu" : ".vtu"),
        m_vtk_stem(vtkSafeStem(experiment_name)),
        m_sol_pvd(m_output_dir / (experiment_name + "_sol.pvd")),
        m_diag_pvd(m_output_dir / (experiment_name + "_diag.pvd")) {
    // Only rank 0 creates the shared output directory; other ranks must wait
    // (via the barrier) before writing into it, or MeshExporterSubmesh::save()
    // may race against directory creation.
    if (vulpes::mpi::root()) {
      std::filesystem::create_directories(m_output_dir);
    }
    if constexpr (MeshType::parallel()) {
      MPI_Barrier(MPI_COMM_WORLD);
    }
    int64_t tmp = std::llround(final_time * 1000.0);
    while (tmp >= 10) {
      ++m_time_digits;
      tmp /= 10;
    }
  }

  /// Write the sol and diag files of one snapshot and update both .pvd files.
  void write(real_t t, const vulpes::la::Vector& u) {
    const std::string sol_name = fileName("sol", t);
    exportSolution(u, "swe", sol_name);
    pcout << " Exported snapshot at t=" << t << " to "
          << (m_output_dir / sol_name).string() << std::endl;

    const std::string diag_name = fileName("diag", t);
    exportDerivedFields(u, diag_name);
    pcout << " Exported diagnostics at t=" << t << " to "
          << (m_output_dir / diag_name).string() << std::endl;

    m_sol_entries.push_back({t, sol_name});
    m_diag_entries.push_back({t, diag_name});
    // Collections list a snapshot only after every rank has written it.
    if constexpr (MeshType::parallel()) {
      MPI_Barrier(MPI_COMM_WORLD);
    }
    if (vulpes::mpi::root()) {
      writePvdCollection(m_sol_pvd, m_sol_entries);
      writePvdCollection(m_diag_pvd, m_diag_entries);
    }
  }

  /// Write the exact solution and, in one file, the evolution error
  /// u_h - Proj(u_exact) and the total error u_h - u_exact at the final time.
  void writeFinalError(
      real_t t,
      const vulpes::la::Vector& u_final,
      const vulpes::la::Vector& u_exact_final) const {
    std::string name = fileName("sol_exact", t);
    exportSolution(u_exact_final, "swe_exact", name);
    pcout << " Exported final exact solution at t=" << t << " to "
          << (m_output_dir / name).string() << std::endl;

    namespace postproc = vulpes::postprocessing;
    const auto& dof_handler = m_dg_assembly.getContext().dof_handler;
    const auto& cell_manager = m_dg_assembly.getContext().cell_manager;
    const std::vector<std::string> field_names = {"h", "u", "v"};

    // Construct u_error with the same block size as u_final so that
    // VecCopy works for both scalar (NFields=1) and blocked (NFields>1)
    // vectors.
    const auto u_bs = static_cast<std::size_t>(u_final.getBlockSize());
    vulpes::la::Vector u_error(dof_handler, u_bs);
    u_error.copy(u_final);
    u_error.add(-1.0, u_exact_final);

    vulpes::geometry::MeshExporterSubmesh exporter(m_mesh, 10);
    attachComponentFields(
        exporter, u_error, dof_handler, cell_manager, "swe_evolution_error",
        field_names);

    // Total error formed in double at each visualization vertex: the stored
    // float32 fields cannot resolve it against a large mean depth.
    using Point = typename MeshType::SelfPoint;
    using VertexData = vulpes::datastructure::CrsMap<real_t, index_t>;
    const auto& vtk_grids = exporter.getVtkGrids();
    std::vector<VertexData> dg_vis;
    for (std::size_t f = 0; f < u_bs; ++f) {
      dg_vis.push_back(postproc::projectSolutionSubmesh(
          exporter, dof_handler, cell_manager,
          vulpes::la::extractComponent(u_final, dof_handler, f)));
    }
    std::vector<std::vector<std::vector<real_t>>> total(
        u_bs, std::vector<std::vector<real_t>>(vtk_grids.size()));
    for (std::size_t g = 0; g < vtk_grids.size(); ++g) {
      vtkPoints* points = vtk_grids[g]->GetPoints();
      const auto n_pts = static_cast<std::size_t>(points->GetNumberOfPoints());
      for (std::size_t f = 0; f < u_bs; ++f) {
        total[f][g].resize(n_pts);
      }
      for (std::size_t i = 0; i < n_pts; ++i) {
        double buffer[3];
        points->GetPoint(static_cast<vtkIdType>(i), buffer);
        const Point pt = Eigen::Map<const Point>(buffer);
        const auto exact = m_dg_assembly.physics().exactStateAtPoint(pt, t);
        for (std::size_t f = 0; f < u_bs; ++f) {
          total[f][g][i] =
              dg_vis[f][g][i] - exact[static_cast<Eigen::Index>(f)];
        }
      }
    }
    for (std::size_t f = 0; f < u_bs; ++f) {
      exporter.attachVertexData(
          "swe_total_error_" + field_names[f], VertexData(total[f]));
    }
    attachTotalErrorCellMeans(exporter, u_final, t, field_names);

    name = fileName("sol_error", t);
    exporter.save((m_output_dir / name).string());
    pcout << " Exported final error at t=" << t << " to "
          << (m_output_dir / name).string() << std::endl;
  }

 private:
  // Cell mean of the total error, int_K (u_h - u_exact) dx / |K|, one value per
  // cell for each field, with the error-norm quadrature: exact, whereas an
  // average over the visualization vertices is not.
  template <typename ExporterType>
  void attachTotalErrorCellMeans(
      const ExporterType& exporter,
      const vulpes::la::Vector& u_final,
      real_t t,
      const std::vector<std::string>& field_names) const {
    namespace fe = vulpes::fe;
    constexpr std::size_t Dim = MeshType::self_dim;
    using Point = Eigen::Vector<real_t, Dim>;
    auto& context = m_dg_assembly.getContext();
    using FeSpaceType = std::decay_t<decltype(context.fe_space)>;
    using DofHandlerType = std::decay_t<decltype(context.dof_handler)>;
    const std::size_t p = context.fe_space.order();
    const uint32_t degree = swe_constants::errorNormQuadratureDegree(p);
    const auto n_cells = static_cast<std::size_t>(m_mesh.nLocEntity(Dim));

    fe::FeExpressionFunctionWrapper<Dim> one(
        [](const Point&) -> real_t { return 1.0; }, 0);
    vulpes::assemble::ScalarExpressionIntegrator<
        MeshType, FeSpaceType, decltype(one)>
        area_integrator(m_mesh, context.cell_manager, one, degree);
    std::vector<real_t> area(n_cells);
    for (std::size_t c = 0; c < n_cells; ++c) {
      area[c] = area_integrator.integrateCell(
          static_cast<typename MeshType::index_t>(c));
    }

    const auto u_bs = static_cast<std::size_t>(u_final.getBlockSize());
    for (std::size_t f = 0; f < u_bs; ++f) {
      const auto u_f =
          vulpes::la::extractComponent(u_final, context.dof_handler, f);
      fe::FeExactExpressionFeProjection<Dim, FeSpaceType, DofHandlerType> u_h(
          u_f, context.fe_space, context.dof_handler);
      fe::FeExpressionFunctionWrapper<Dim> exact(
          [this, t, f](const Point& pt) -> real_t {
            return m_dg_assembly.physics().exactStateAtPoint(
                pt, t)[static_cast<Eigen::Index>(f)];
          },
          swe_constants::referenceFunctionOrder(p));
      auto error = u_h - exact;
      vulpes::assemble::ScalarExpressionIntegrator<
          MeshType, FeSpaceType, decltype(error)>
          error_integrator(m_mesh, context.cell_manager, error, degree);
      std::vector<real_t> mean(n_cells);
      for (std::size_t c = 0; c < n_cells; ++c) {
        mean[c] = error_integrator.integrateCell(
                      static_cast<typename MeshType::index_t>(c)) /
                  area[c];
      }
      exporter.attachCellData("swe_total_error_mean_" + field_names[f], mean);
    }
  }

  std::string fileName(const std::string& series, real_t t) const {
    std::ostringstream tss;
    tss << std::setw(static_cast<int>(m_time_digits)) << std::setfill('0')
        << std::llround(t * 1000.0);
    return m_vtk_stem + "_" + series + "_t" + tss.str() + m_ext;
  }

  void exportSolution(
      const vulpes::la::Vector& u,
      const std::string& base_name,
      const std::string& file_name) const {
    vulpes::geometry::MeshExporterSubmesh exporter(m_mesh, 10);
    attachComponentFields(
        exporter, u, m_dg_assembly.getContext().dof_handler,
        m_dg_assembly.getContext().cell_manager, base_name, {"h", "u", "v"});
    exporter.save((m_output_dir / file_name).string());
  }

  void exportDerivedFields(
      const vulpes::la::Vector& u, const std::string& file_name) {
    namespace postproc = vulpes::postprocessing;
    const auto& dof_handler = m_dg_assembly.getContext().dof_handler;
    const auto& cell_manager = m_dg_assembly.getContext().cell_manager;
    const real_t f_cor = m_dg_assembly.physics().coriolisParameter();

    // Vorticity as a full-order scalar DG field.
    auto zeta_dg = m_dg_assembly.computeVorticity(u);

    // Extract and project h, u_vel, v_vel, zeta to visualization submesh.
    const auto h_comp = vulpes::la::extractComponent(u, dof_handler, 0);
    const auto u_comp = vulpes::la::extractComponent(u, dof_handler, 1);
    const auto v_comp = vulpes::la::extractComponent(u, dof_handler, 2);

    vulpes::geometry::MeshExporterSubmesh exporter(m_mesh, 10);
    const auto h_vis = postproc::projectSolutionSubmesh(
        exporter, dof_handler, cell_manager, h_comp);
    const auto u_vis = postproc::projectSolutionSubmesh(
        exporter, dof_handler, cell_manager, u_comp);
    const auto v_vis = postproc::projectSolutionSubmesh(
        exporter, dof_handler, cell_manager, v_comp);
    const auto zeta_vis = postproc::projectSolutionSubmesh(
        exporter, dof_handler, cell_manager, zeta_dg);

    // PV and KE computed pointwise at each visualization vertex.
    // Both are built as CrsMaps mirroring the row structure of zeta_vis
    // (one row per VTK grid block, one scalar value per vertex).
    const std::size_t n_grids = static_cast<std::size_t>(zeta_vis.size());
    std::vector<std::vector<real_t>> pv_data(n_grids);
    std::vector<std::vector<real_t>> ke_data(n_grids);
    for (std::size_t g = 0; g < n_grids; ++g) {
      const auto zeta_row = zeta_vis[g];
      const auto h_row = h_vis[g];
      const auto u_row = u_vis[g];
      const auto v_row = v_vis[g];
      const std::size_t n_pts_g = static_cast<std::size_t>(zeta_row.size());
      pv_data[g].resize(n_pts_g);
      ke_data[g].resize(n_pts_g);
      for (std::size_t i = 0; i < n_pts_g; ++i) {
        pv_data[g][i] = (h_row[i] > swe_constants::depth_floor)
                            ? (zeta_row[i] + f_cor) / h_row[i]
                            : 0.0;
        ke_data[g][i] = 0.5 * (u_row[i] * u_row[i] + v_row[i] * v_row[i]);
      }
    }
    vulpes::datastructure::CrsMap<real_t, index_t> pv_vis(pv_data);
    vulpes::datastructure::CrsMap<real_t, index_t> ke_vis(ke_data);

    exporter.attachVertexData("vorticity", zeta_vis);
    exporter.attachVertexData("pv", pv_vis);
    exporter.attachVertexData("ke", ke_vis);
    exporter.save((m_output_dir / file_name).string());
  }

  const MeshType& m_mesh;
  DGAssemblyType& m_dg_assembly;
  std::filesystem::path m_output_dir;
  std::string m_ext;
  std::string m_vtk_stem;
  std::filesystem::path m_sol_pvd;
  std::filesystem::path m_diag_pvd;
  std::size_t m_time_digits = 4;
  std::vector<std::pair<real_t, std::string>> m_sol_entries;
  std::vector<std::pair<real_t, std::string>> m_diag_entries;
};

template <typename MeshType>
/**
 * @brief Export the mesh geometry as a VTU file.
 * @tparam MeshType Mesh type.
 * @param mesh Mesh instance.
 * @param experiment_name Output directory and filename prefix.
 */
inline void exportMesh(
    const MeshType& mesh,
    const std::string& experiment_name,
    const std::string& output_path = "output") {
  const std::filesystem::path output_dir =
      std::filesystem::path(output_path) / experiment_name;
  std::filesystem::create_directories(output_dir);
  vulpes::geometry::MeshExporter mesh_exporter(mesh);
  std::string file = (output_dir / (experiment_name + "_mesh.vtu")).string();
  mesh_exporter.save(file);
  pcout << " Exported mesh to " << file << std::endl;
}

/**
 * @brief Scalar diagnostics time series, written to a CSV file one row at a
 *   time and flushed, so a stopped run keeps every row. Rank 0 writes; other
 *   ranks ignore the calls.
 *
 * Columns: time, mass_h, mass_u, mass_v, L2_h, L2_u, L2_v,
 *          kinetic_energy, potential_energy, total_energy, enstrophy,
 *          potential_enstrophy, vorticity_integral, available_energy.
 */
class DiagnosticsCsv {
 public:
  /**
   * @param experiment_name Used to name the file and subdirectory.
   * @param output_path Root output directory.
   */
  DiagnosticsCsv(
      const std::string& experiment_name, const std::string& output_path) {
    if (!vulpes::mpi::root()) {
      return;
    }
    const std::filesystem::path output_dir =
        std::filesystem::path(output_path) / experiment_name;
    std::filesystem::create_directories(output_dir);
    const std::filesystem::path csv_path =
        output_dir / (experiment_name + "_diagnostics.csv");
    m_file.open(csv_path);
    m_file << "time,mass_h,mass_u,mass_v,L2_h,L2_u,L2_v,"
              "kinetic_energy,potential_energy,total_energy,"
              "enstrophy,potential_enstrophy,vorticity_integral,"
              "available_energy\n";
    m_file << std::scientific << std::setprecision(12);
    pcout << " Writing diagnostics CSV to " << csv_path.string() << std::endl;
  }

  /// Append one row (DGAssembly::Diagnostic).
  template <typename DiagnosticType>
  void append(const DiagnosticType& d) {
    if (!m_file.is_open()) {
      return;
    }
    m_file << d.time << "," << d.mass_by_field[0] << "," << d.mass_by_field[1]
           << "," << d.mass_by_field[2] << "," << d.l2_norm_by_field[0] << ","
           << d.l2_norm_by_field[1] << "," << d.l2_norm_by_field[2] << ","
           << d.kinetic_energy << "," << d.potential_energy << ","
           << d.total_energy << "," << d.enstrophy << ","
           << d.potential_enstrophy << "," << d.vorticity_integral << ","
           << d.available_energy << "\n";
    m_file.flush();
  }

 private:
  std::ofstream m_file;
};

// ----------------------------------------------------------------------
// Mesh Loading
// ----------------------------------------------------------------------

inline auto getPeriodicMeshes2D(
    index_t n_lvls, const std::string& base_path = "") {
  const std::string path =
      base_path.empty() ? vulpes::getVulpesRoot() + "/test/data/" : base_path;
  std::vector<vulpes::geometry::Mesh2D<real_t, index_t>> meshes;
  if (n_lvls > 8) {
    n_lvls = 8;
  }
  if (n_lvls > 0) {
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      meshes.push_back(vulpes::geometry::mesh2d::read<real_t, index_t>(
          path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
          "_voronoi.vtu"));
    }
  } else {
    meshes.push_back(vulpes::geometry::mesh2d::read<real_t, index_t>(
        vulpes::getVulpesRoot() +
        "/examples/data/mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

inline auto getRectanglePeriodicMeshes2D(index_t n_lvls, bool tria_elements) {
  std::vector<vulpes::geometry::Mesh2D<real_t, index_t>> meshes;
  if (n_lvls <= 0) {
    meshes.push_back(
        vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
            {0.0, 0.0}, {1.0, 1.0}, {3, 3}, tria_elements));
    return meshes;
  }
  for (index_t i = 0; i <= n_lvls; ++i) {
    const index_t n = static_cast<index_t>(1) << (2 + i);
    meshes.push_back(
        vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
            {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria_elements));
  }
  return meshes;
}

// Thrown only for a genuinely unrecognized mesh_kind, so callers can
// distinguish it from I/O/parse failures of a valid kind (missing mesh_path,
// file-not-found, bad VTU), which throw plain std::runtime_error.
struct UnknownMeshKindError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline bool isMeshList(const std::string& mesh_path) {
  return std::filesystem::path(mesh_path).extension() == ".txt";
}

// Reads a newline-separated list of VTU mesh paths, ordered coarse to fine
// (list index == refinement level). Blank lines and lines starting with '#'
// are skipped. Relative entries are resolved against the list file's own
// directory, so the list stays valid regardless of the caller's cwd.
inline auto readMeshList(const std::string& list_path) {
  std::ifstream in(list_path);
  if (!in) {
    throw std::runtime_error("Could not open mesh list file: " + list_path);
  }
  const std::filesystem::path base_dir =
      std::filesystem::path(list_path).parent_path();
  std::vector<std::string> paths;
  std::string line;
  while (std::getline(in, line)) {
    const auto first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
      continue;
    }
    const auto last = line.find_last_not_of(" \t\r\n");
    line = line.substr(first, last - first + 1);
    if (line.empty() || line[0] == '#') {
      continue;
    }
    const std::filesystem::path p(line);
    paths.push_back((p.is_absolute() ? p : base_dir / p).string());
  }
  return paths;
}

inline auto getMeshes(
    const std::string& kind,
    index_t n_lvls,
    const std::string& mesh_path = "") {
  if (kind == "voronoi_periodic") {
    return getPeriodicMeshes2D(n_lvls);
  }
  if (kind == "rectangle_periodic_quad") {
    return getRectanglePeriodicMeshes2D(n_lvls, false);
  }
  if (kind == "rectangle_periodic_tri") {
    return getRectanglePeriodicMeshes2D(n_lvls, true);
  }
  if (kind == "custom") {
    if (mesh_path.empty()) {
      throw std::runtime_error(
          "mesh_kind='custom' requires a non-empty mesh_path in the JSON");
    }
    std::vector<vulpes::geometry::Mesh2D<real_t, index_t>> v;
    if (isMeshList(mesh_path)) {
      const auto paths = readMeshList(mesh_path);
      if (paths.empty()) {
        throw std::runtime_error("Mesh list file is empty: " + mesh_path);
      }
      // n_lvls caps how far into the (coarse-to-fine) list we go, clamped to
      // what the list actually has, so convergence_levels can be used to
      // experiment with fewer/coarser levels without editing the list file.
      std::size_t max_idx = paths.size() - 1;
      if (n_lvls >= 0) {
        max_idx = std::min(max_idx, static_cast<std::size_t>(n_lvls));
      }
      for (std::size_t i = 0; i <= max_idx; ++i) {
        v.push_back(vulpes::geometry::mesh2d::read<real_t, index_t>(paths[i]));
      }
    } else {
      v.push_back(vulpes::geometry::mesh2d::read<real_t, index_t>(mesh_path));
    }
    return v;
  }
  throw UnknownMeshKindError("Unknown mesh kind: " + kind);
}

inline auto loadSingleMesh(
    const std::string& kind, index_t level, const std::string& mesh_path = "") {
  if (kind == "voronoi_periodic") {
    return vulpes::geometry::mesh2d::read<real_t, index_t>(
        vulpes::getVulpesRoot() + "/test/data/mesh/mesh_periodic_p" +
        std::to_string(level) + "_voronoi.vtu");
  }
  if (kind == "custom") {
    if (mesh_path.empty()) {
      throw std::runtime_error(
          "mesh_kind='custom' requires a non-empty mesh_path in the JSON");
    }
    if (isMeshList(mesh_path)) {
      const auto paths = readMeshList(mesh_path);
      if (level < 0 || static_cast<std::size_t>(level) >= paths.size()) {
        throw std::runtime_error(
            "mesh_kind='custom' level " + std::to_string(level) +
            " out of range for mesh list '" + mesh_path + "' (" +
            std::to_string(paths.size()) + " entries)");
      }
      return vulpes::geometry::mesh2d::read<real_t, index_t>(
          paths[static_cast<std::size_t>(level)]);
    }
    return vulpes::geometry::mesh2d::read<real_t, index_t>(mesh_path);
  }
  const index_t n = static_cast<index_t>(1) << (2 + level);
  if (kind == "rectangle_periodic_quad") {
    return vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, false);
  }
  if (kind == "rectangle_periodic_tri") {
    return vulpes::geometry::mesh2d::rectangle_periodic<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, true);
  }
  throw UnknownMeshKindError("Unknown mesh kind: " + kind);
}

inline void printMeshKindOptions() {
  pcout << "Available mesh kinds:\n"
        << "  voronoi_periodic        : Voronoi meshes from test/data/mesh/ "
           "(periodic)\n"
        << "  rectangle_periodic_quad : Structured periodic rectangle "
           "meshes (quads), 3x3 default or 16..256 levels\n"
        << "  rectangle_periodic_tri  : Structured periodic rectangle "
           "meshes (triangles), 3x3 default or 16..256 levels\n"
        << "  custom                  : Single user-supplied VTU file, or "
           "a .txt file listing VTU paths one per line ordered coarse to "
           "fine (list index == level, convergence_levels caps how far "
           "into the list to go); set mesh_path accordingly\n"
        << std::endl;
}

// Parse a domain size expression string (may use math constants like pi).
// Evaluate a constant math expression string using a shared set of named
// constants:
//   pi           = 3.14159...
//   earth_radius = 6371220.0  [m],       WGS84 mean radius
//   earth_omega  = 7.292e-5   [rad/s],   Earth rotation rate
//   earth_g      = 9.80616    [m/s^2],   standard gravity
inline real_t parseScalarExpr(const std::string& expr_str) {
  mathpresso::Context ctx;
  ctx.addBuiltIns();
  ctx.addConstant("pi", swe_constants::pi);
  ctx.addConstant("earth_radius", swe_constants::earth_radius);
  ctx.addConstant("earth_omega", swe_constants::earth_omega);
  ctx.addConstant("earth_g", swe_constants::earth_g);
  mathpresso::Expression expr;
  auto err = expr.compile(ctx, expr_str.c_str(), mathpresso::kNoOptions);
  if (err != mathpresso::kErrorOk) {
    throw std::runtime_error(
        "parseScalarExpr: failed to parse '" + expr_str +
        "' (mathpresso error " + std::to_string(err) + ")");
  }
  double dummy = 0.0;
  return static_cast<real_t>(expr.evaluate(&dummy));
}

// Read a JSON field as either a plain number or an expression string, falling
// back to default_val when the key is absent.
inline real_t parseJsonScalar(
    const nlohmann::json& obj, const std::string& key, real_t default_val) {
  if (!obj.contains(key)) {
    return default_val;
  }
  const auto& v = obj[key];
  if (v.is_number()) {
    return v.get<real_t>();
  }
  return parseScalarExpr(v.get<std::string>());
}

// Returns 0.0 if the field is absent or set to "0", meaning "use mesh as-is".
inline real_t parseDomainSizeExpr(const std::string& expr_str) {
  return parseScalarExpr(expr_str);
}

// Rescale mesh vertex coordinates and periodic metadata to a target domain
// [0,Lx] x [0,Ly].
//
// The reference domain size (bbox_x, bbox_y) is taken from the mesh's
// XPeriod/YPeriod metadata when present (the true periodic box size), else
// from the vertex coordinate bounding box.
//
// Three cases:
//   Lx == 0 (or Ly == 0): no-op; mesh is used as-is (non-dimensional mode).
//   |Lx - bbox_x| / bbox_x < 1%: mesh already in dimensional units; log and
//     return without rescaling (avoids double-scaling on reload).
//   Otherwise: scale vertices by (Lx/bbox_x, Ly/bbox_y) and update the
//     XPeriod, YPeriod, GhostVertices_x/y metadata so periodic BCs remain
//     geometrically consistent.
template <typename MeshType>
inline void rescaleMesh(MeshType& mesh, real_t Lx, real_t Ly) {
  if (Lx == 0.0 || Ly == 0.0) {
    return;
  }

  // Prefer the mesh's own XPeriod/YPeriod metadata as the true domain size:
  // Voronoi cell-corner vertices don't generally touch the periodic
  // boundary, so scanning the vertex coordinates for a bounding box
  // under-measures the domain (often anisotropically) and would rescale the
  // mesh into the wrong aspect ratio. Fall back to the vertex-bbox scan only
  // for meshes without period metadata (e.g. non-periodic custom meshes).
  const auto& md_in = mesh.getMetadata();
  real_t bbox_x, bbox_y;
  if (md_in.doubles.count("XPeriod") && md_in.doubles.count("YPeriod")) {
    bbox_x = md_in.doubles.at("XPeriod").front();
    bbox_y = md_in.doubles.at("YPeriod").front();
  } else {
    auto& vtxs = mesh.getVertexes();
    real_t xmin = std::numeric_limits<real_t>::max();
    real_t xmax = -xmin, ymin = xmin, ymax = -xmin;
    for (const auto& v : vtxs) {
      xmin = std::min(xmin, v[0]);
      xmax = std::max(xmax, v[0]);
      ymin = std::min(ymin, v[1]);
      ymax = std::max(ymax, v[1]);
    }
    bbox_x = xmax - xmin;
    bbox_y = ymax - ymin;
  }
  assert(
      bbox_x > 0.0 && bbox_y > 0.0 && "rescaleMesh: degenerate bounding box");

  constexpr real_t tol = 0.01;
  if (std::abs(Lx - bbox_x) / bbox_x < tol &&
      std::abs(Ly - bbox_y) / bbox_y < tol) {
    pcout << "rescaleMesh: mesh bounding box (" << bbox_x << " x " << bbox_y
          << ") matches requested domain (" << Lx << " x " << Ly
          << ") within 1% - no rescaling applied.\n";
    return;
  }

  const real_t sx = Lx / bbox_x;
  const real_t sy = Ly / bbox_y;
  for (auto& v : mesh.getVertexes()) {
    v[0] *= sx;
    v[1] *= sy;
  }

  auto& md = mesh.getMetadata();
  for (const auto* key : {"XPeriod", "GhostVertices_x"}) {
    if (md.doubles.count(key)) {
      for (auto& val : md.doubles.at(key)) {
        val *= sx;
      }
    }
  }
  for (const auto* key : {"YPeriod", "GhostVertices_y"}) {
    if (md.doubles.count(key)) {
      for (auto& val : md.doubles.at(key)) {
        val *= sy;
      }
    }
  }

  pcout << "rescaleMesh: scaled mesh from (" << bbox_x << " x " << bbox_y
        << ") to (" << Lx << " x " << Ly << ").\n";
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_RUNTIME_UTILITIES_HPP_
