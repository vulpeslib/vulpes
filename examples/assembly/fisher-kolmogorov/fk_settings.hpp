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

// Author: Nicola De March <nicola.demarch@polimi.it>

// Reading of the JSON settings files and preparation of the simulations
// (meshes, linear solver types).
//  - parseSimulationSettings:  settings of a single run (fk_main);
//  - parseConvergenceSettings: settings of a convergence study
//    (fk_main_convergence).
// Both share the CommonSettings (physics, discretisation, time integration,
// linear solver). Vectors in the JSON file must have 'dim' components.
//
// The JSON file is split in sections, every key is optional:
//   "discretization":   order, penalty, penalty_type
//   "physics":          alpha, d_ext, d_axn, fiber_direction
//   "problem":          type (travelling_wave, seed, sine, linear) and one
//                       section per problem with its own parameters:
//                         "travelling_wave": direction, position
//                         "seed":            center, sigma
//                         "sine":            frequency
//   "time_integration": time_step, final_time, picard_iterations, picard_tol
//   "linear_solver":    solver, preconditioner, rtol, max_iterations,
//                       linear_preconditioner, "gamg" (options of GAMG)
//   "mesh":             file (fk_main) or files / "cartesian" (convergence)
//   "output":           path, interval, vtu_min_subcells (fk_main)

#ifndef VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_FK_SETTINGS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_FK_SETTINGS_HPP_

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "examples/assembly/fisher-kolmogorov/fk_config.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_physics.hpp"
#include "vulpes/la/gamg.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/utils/pcout.hpp"

namespace fk_example {

using json = nlohmann::json;

// Physical parameters (FKParameters, fk_physics.hpp) and discretisation
struct CommonSettings : FKParameters {
  index_t order;
  scalar_t penalty;
  std::string penalty_type;
  // Time integration
  scalar_t time_step;
  scalar_t final_time;
  // Picard iterations per step (0: semi-implicit scheme) and relative
  // tolerance on their increment
  index_t picard_iterations;
  scalar_t picard_tol;
  // Linear solver of each time step
  std::string solver;
  std::string preconditioner;
  scalar_t rtol;
  index_t max_iterations;
  // Options of the GAMG preconditioner ('gamg' object of the JSON file)
  vulpes::la::DataGAMG gamg;
  // Precondition with the linear part M + h A / 2 only, set up once
  bool linear_preconditioner;
  std::string output_path;
};

struct SimulationSettings : CommonSettings {
  std::string mesh_file;
  index_t output_interval;
  index_t vtu_min_subcells;
};

struct ConvergenceSettings : CommonSettings {
  // Either a list of mesh files...
  std::vector<std::string> mesh_files;
  // ... or Cartesian meshes of the unit square / cube with
  // n_start * 2^l divisions per direction, l = 0, ..., n_levels - 1
  index_t cartesian_n_start;
  index_t cartesian_n_levels;
  bool cartesian_simplex;
};

namespace internal {

inline json readJson(const std::string& filename) {
  pcout << "Using as settings file: " << filename << std::endl;
  std::ifstream f(filename);
  if (!f) {
    abortRun("cannot open file " + filename);
  }
  return json::parse(f);
}

// e_d, the last unit vector (the "vertical" direction)
inline std::vector<double> lastUnitVector() {
  std::vector<double> e(dim, 0.0);
  e.back() = 1.0;
  return e;
}

inline VectorD toVectorD(const std::vector<double>& v, const std::string& key) {
  if (v.size() != dim) {
    abortRun("'" + key + "' must have " + std::to_string(dim) + " components.");
  }
  return Eigen::Map<const VectorD>(v.data());
}

// Section 'key' of j, empty if missing
inline json section(const json& j, const std::string& key) {
  const json sec = j.value(key, json::object());
  if (!sec.is_object()) {
    abortRun("'" + key + "' must be a JSON object.");
  }
  return sec;
}

// The flat format of the old settings files is not read anymore: abort
// instead of silently using the default values
inline void checkFormat(const json& j) {
  for (const char* key :
       {"order", "alpha", "time_step", "solver", "mesh_file", "mesh_files",
        "output_path"}) {
    if (j.contains(key)) {
      abortRun(
          std::string("'") + key +
          "' at the top level: the settings file uses the old flat format, "
          "see the sections in fk_settings.hpp.");
    }
  }
  if (j.contains("problem") && !j["problem"].is_object()) {
    abortRun("'problem' must be an object with the 'type' of the problem.");
  }
}

inline VectorD readDirection(
    const json& j, const std::string& key, const std::vector<double>& def) {
  const VectorD d = toVectorD(j.value(key, def), key);
  if (d.norm() == 0.0) {
    abortRun("'" + key + "' must be a non-zero vector.");
  }
  return d.normalized();
}

// The polynomial order can be overridden by the second command-line argument
inline void parseCommon(
    const json& j,
    int argc,
    char* argv[],
    const std::string& default_problem,
    CommonSettings& s) {
  checkFormat(j);

  const json disc = section(j, "discretization");
  s.order = argc > 2 ? std::atoi(argv[2]) : disc.value("order", 2);
  s.penalty = disc.value("penalty", 3.0);
  s.penalty_type = disc.value("penalty_type", "kb");

  const json phys = section(j, "physics");
  s.alpha = phys.value("alpha", 1.0);
  s.d_ext = phys.value("d_ext", 1.0);
  s.d_axn = phys.value("d_axn", 0.0);
  std::vector<double> e1(dim, 0.0);
  e1[0] = 1.0;
  s.fiber_direction = readDirection(phys, "fiber_direction", e1);

  const json prob = section(j, "problem");
  s.problem = prob.value("type", default_problem);
  const json wave = section(prob, "travelling_wave");
  s.wave_direction = readDirection(wave, "direction", lastUnitVector());
  s.wave_position = wave.value("position", 0.0);
  const json seed = section(prob, "seed");
  s.seed_center = toVectorD(
      seed.value("center", std::vector<double>(dim, 0.0)), "center");
  s.seed_sigma = seed.value("sigma", 8.0);
  const json sine = section(prob, "sine");
  s.frequency = sine.value("frequency", 1.0);

  const json time = section(j, "time_integration");
  s.time_step = time.value("time_step", 1e-2);
  s.final_time = time.value("final_time", 1e-1);
  s.picard_iterations = time.value("picard_iterations", 0);
  s.picard_tol = time.value("picard_tol", 1e-10);

  const json ls = section(j, "linear_solver");
  s.solver = ls.value("solver", "gmres");
  s.preconditioner = ls.value("preconditioner", "bjacobi");
  s.rtol = ls.value("rtol", 1e-10);
  s.max_iterations = ls.value("max_iterations", 1000);
  s.linear_preconditioner = ls.value("linear_preconditioner", false);
  // The DG cell blocks are smoothed with point-block Jacobi, and the
  // prolongators are kept across the time steps (the linearized operator
  // changes its values only)
  const json gamg = section(ls, "gamg");
  s.gamg.threshold = gamg.value("threshold", 0.0);
  s.gamg.n_smooths = gamg.value("n_smooths", 1u);
  s.gamg.aggressive_levels = gamg.value("aggressive_levels", 1u);
  s.gamg.coarse_eq_limit = gamg.value("coarse_eq_limit", 1000u);
  s.gamg.point_block_smoother = gamg.value("point_block_smoother", true);
  s.gamg.reuse_interpolation = gamg.value("reuse_interpolation", true);

  s.output_path =
      section(j, "output").value("path", "output/fisher_kolmogorov/");

  if (s.order < 1) {
    abortRun("polynomial order must be >= 1, got " + std::to_string(s.order));
  }
  if (s.penalty_type != "diameter" && s.penalty_type != "kb" &&
      s.penalty_type != "harmonic") {
    abortRun(
        "unknown penalty_type '" + s.penalty_type +
        "'. Available: diameter, kb, harmonic.");
  }
  if (s.d_ext <= 0.0 || s.d_axn < 0.0) {
    abortRun("'d_ext' must be > 0 and 'd_axn' >= 0.");
  }
  if (s.problem != "travelling_wave" && s.problem != "seed" &&
      s.problem != "sine" && s.problem != "linear") {
    abortRun(
        "unknown problem '" + s.problem +
        "'. Available: travelling_wave, seed, sine, linear.");
  }
  if (s.problem == "travelling_wave" && s.alpha <= 0.0) {
    abortRun("the travelling wave requires 'alpha' > 0.");
  }
  if (s.seed_sigma <= 0.0) {
    abortRun("'problem.seed.sigma' must be > 0.");
  }
  if (s.time_step <= 0.0 || s.final_time < s.time_step) {
    abortRun("'time_step' must be > 0 and <= 'final_time'.");
  }
  if (s.picard_iterations < 0 || s.picard_tol <= 0.0) {
    abortRun("'picard_iterations' must be >= 0 and 'picard_tol' > 0.");
  }
  // The LHS M (1 - h alpha / 2) + h (A_diff + N*) / 2 is symmetric, and
  // positive definite (as CG requires) if h alpha / 2 < 1
  if (s.solver == "cg" && !modified_fk && 0.5 * s.time_step * s.alpha >= 1.0) {
    abortRun("'cg' requires 'time_step' * 'alpha' < 2 (SPD system matrix).");
  }
}

inline void printCommon(const CommonSettings& s) {
  pcout << "- model: "
        << (modified_fk ? "modified Fisher-Kolmogorov" : "Fisher-Kolmogorov")
        << ", dim = " << dim << "\n"
        << "- Solving with p = " << s.order << "\n"
        << "- penalty: " << s.penalty << " (" << s.penalty_type << ")\n"
        << "- alpha: " << s.alpha << "\n"
        << "- D = d_ext I + d_axn a a^T, d_ext = " << s.d_ext
        << ", d_axn = " << s.d_axn << ", a = " << s.fiber_direction.transpose()
        << "\n"
        << "- problem: " << s.problem;
  if (s.problem == "travelling_wave") {
    pcout << " (direction " << s.wave_direction.transpose()
          << ", position " << s.wave_position << ")";
  } else if (s.problem == "seed") {
    pcout << " (center " << s.seed_center.transpose() << ", sigma "
          << s.seed_sigma << ")";
  } else if (s.problem == "sine") {
    pcout << " (frequency " << s.frequency << ")";
  }
  pcout << "\n"
        << "- time_step: " << s.time_step << "\n"
        << "- final_time: " << s.final_time << "\n"
        << "- picard_iterations: " << s.picard_iterations << " (tol "
        << s.picard_tol << ")\n"
        << "- solver: " << s.solver << " + " << s.preconditioner << " (rtol "
        << s.rtol << (s.linear_preconditioner ? ", linear preconditioner" : "")
        << ")\n";
  if (s.preconditioner == "gamg") {
    pcout << "- gamg: threshold " << s.gamg.threshold << ", n_smooths "
          << s.gamg.n_smooths << ", aggressive_levels "
          << s.gamg.aggressive_levels << ", coarse_eq_limit "
          << s.gamg.coarse_eq_limit << ", point_block_smoother "
          << s.gamg.point_block_smoother << ", reuse_interpolation "
          << s.gamg.reuse_interpolation << "\n";
  }
  pcout
        << "- output_path: " << s.output_path << std::endl;
}

}  // namespace internal

// Usage: fk_main <settings.json> [order] [mesh_file]
inline SimulationSettings parseSimulationSettings(int argc, char* argv[]) {
  const json j = internal::readJson(argc > 1 ? argv[1] : "./settings.json");
  SimulationSettings s;
  internal::parseCommon(j, argc, argv, "travelling_wave", s);
  s.mesh_file = argc > 3 ? std::string(argv[3])
                         : internal::section(j, "mesh").value("file", "");
  const json output = internal::section(j, "output");
  s.output_interval = output.value("interval", 10);
  s.vtu_min_subcells = output.value("vtu_min_subcells", 10);

  if (s.mesh_file.empty()) {
    abortRun("'mesh.file' must be set in the settings file.");
  }
  if (s.output_interval < 1 || s.vtu_min_subcells < 1) {
    abortRun("'output.interval' and 'output.vtu_min_subcells' must be >= 1.");
  }

  pcout << "- mesh_file: " << s.mesh_file << "\n";
  internal::printCommon(s);
  pcout << "- output_interval: " << s.output_interval << std::endl;
  return s;
}

// Usage: fk_main_convergence <settings.json> [order]
inline ConvergenceSettings parseConvergenceSettings(int argc, char* argv[]) {
  const json j = internal::readJson(argc > 1 ? argv[1] : "./settings.json");
  ConvergenceSettings s;
  internal::parseCommon(j, argc, argv, "sine", s);
  const json mesh = internal::section(j, "mesh");
  s.mesh_files = mesh.value("files", std::vector<std::string>{});
  const json cartesian = internal::section(mesh, "cartesian");
  s.cartesian_n_start = cartesian.value("n_start", 2);
  s.cartesian_n_levels = cartesian.value("n_levels", 4);
  s.cartesian_simplex = cartesian.value("simplex", false);

  if (s.problem == "seed") {
    abortRun("the convergence study needs an exact solution, not 'seed'.");
  }
  if (s.mesh_files.empty() &&
      (s.cartesian_n_start < 1 || s.cartesian_n_levels < 1)) {
    abortRun("'mesh.cartesian': 'n_start' and 'n_levels' must be >= 1.");
  }
  // ParallelMesh needs more cells than ranks
  if (s.mesh_files.empty() &&
      std::pow(s.cartesian_n_start, dim) <= vulpes::mpi::size()) {
    abortRun(
        "'mesh.cartesian': the coarsest mesh must have more cells (n_start^" +
        std::to_string(dim) + ") than MPI ranks.");
  }

  if (s.mesh_files.empty()) {
    pcout << "- cartesian meshes: n_start = " << s.cartesian_n_start
          << ", n_levels = " << s.cartesian_n_levels
          << (s.cartesian_simplex ? ", simplices" : ", tensor cells") << "\n";
  } else {
    pcout << "- mesh_files:";
    for (const auto& f : s.mesh_files) {
      pcout << " " << f;
    }
    pcout << "\n";
  }
  internal::printCommon(s);
  return s;
}

inline vulpes::la::LinearSolver::Type solverType(const std::string& name) {
  using vulpes::la::LinearSolver;
  if (name == "cg") {
    return LinearSolver::CG;
  }
  if (name == "gmres") {
    return LinearSolver::GMRES;
  }
  if (name == "bicgstab") {
    return LinearSolver::BiCGStab;
  }
  if (name == "preonly") {
    return LinearSolver::PrecondOnly;
  }
  abortRun(
      "unknown solver '" + name +
      "'. Available: cg, gmres, bicgstab, preonly.");
}

inline vulpes::la::LinearSolver::PrecondType precondType(
    const std::string& name) {
  using vulpes::la::LinearSolver;
  if (name == "none") {
    return LinearSolver::NoPrecond;
  }
  if (name == "jacobi") {
    return LinearSolver::Jacobi;
  }
  if (name == "bjacobi") {
    return LinearSolver::BlockJacobi;
  }
  if (name == "asm") {
    return LinearSolver::ASM;
  }
  if (name == "boomeramg") {
    return LinearSolver::BoomerAMG;
  }
  if (name == "mumps") {
    return LinearSolver::MUMPS;
  }
  if (name == "gamg") {
    return LinearSolver::GAMG;
  }
  abortRun(
      "unknown preconditioner '" + name +
      "'. Available: none, jacobi, bjacobi, asm, boomeramg, mumps, gamg.");
}

// The mesh is read on rank 0 only and then distributed among the ranks
inline ParallelMeshType readMesh(const std::string& path) {
  pcout << "Reading mesh from: " << path << std::endl;
  return ParallelMeshType([&]() {
    if (!std::filesystem::exists(path)) {
      abortRun("mesh file '" + path + "' does not exist.");
    }
    if constexpr (dim == 2) {
      return vulpes::geometry::mesh2d::read<scalar_t, index_t>(path);
    } else {
      return vulpes::geometry::mesh3d::readVTU<scalar_t, index_t>(path);
    }
  });
}

// Unit square / cube with n divisions per direction
inline ParallelMeshType cartesianMesh(index_t n, bool simplex) {
  pcout << "Generating Cartesian mesh with " << n << " divisions" << std::endl;
  return ParallelMeshType([&]() {
    if constexpr (dim == 2) {
      return vulpes::geometry::mesh2d::rectangle<scalar_t, index_t>(
          {0.0, 0.0}, {1.0, 1.0}, {n, n}, simplex);
    } else {
      return vulpes::geometry::mesh3d::rect_cuboid<scalar_t, index_t>(
          {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, simplex);
    }
  });
}

// Number of meshes of the convergence study and the generator of the i-th
// one (meshes are generated one at a time to keep the memory low)
inline std::size_t nConvergenceMeshes(const ConvergenceSettings& s) {
  return s.mesh_files.empty() ? static_cast<std::size_t>(s.cartesian_n_levels)
                              : s.mesh_files.size();
}

inline std::string convergenceMeshName(
    const ConvergenceSettings& s, std::size_t i) {
  if (!s.mesh_files.empty()) {
    return std::filesystem::path(s.mesh_files[i]).stem().string();
  }
  return "cartesian_" + std::to_string(s.cartesian_n_start * (index_t{1} << i));
}

inline ParallelMeshType convergenceMesh(
    const ConvergenceSettings& s, std::size_t i) {
  if (!s.mesh_files.empty()) {
    return readMesh(s.mesh_files[i]);
  }
  return cartesianMesh(
      s.cartesian_n_start * (index_t{1} << i), s.cartesian_simplex);
}

}  // namespace fk_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_FK_SETTINGS_HPP_
