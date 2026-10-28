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

#ifndef VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_SETTINGS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_SETTINGS_HPP_

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "examples/assembly/fisher-kolmogorov/fk_config.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_physics.hpp"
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
  s.order = argc > 2 ? std::atoi(argv[2]) : j.value("order", 2);
  s.penalty = j.value("penalty", 3.0);
  s.penalty_type = j.value("penalty_type", "kb");
  s.alpha = j.value("alpha", 1.0);
  // 'diffusion' is accepted in place of 'd_ext' for backward compatibility
  s.d_ext = j.contains("d_ext") ? j["d_ext"].get<double>()
                                : j.value("diffusion", 1.0);
  s.d_axn = j.value("d_axn", 0.0);
  std::vector<double> e1(dim, 0.0);
  e1[0] = 1.0;
  s.fiber_direction = readDirection(j, "fiber_direction", e1);
  s.problem = j.value("problem", default_problem);
  s.wave_direction = readDirection(j, "wave_direction", lastUnitVector());
  s.wave_position = j.value("wave_position", 0.0);
  s.seed_center = toVectorD(
      j.value("seed_center", std::vector<double>(dim, 0.0)), "seed_center");
  s.seed_sigma = j.value("seed_sigma", 8.0);
  s.frequency = j.value("frequency", 1.0);
  s.time_step = j.value("time_step", 1e-2);
  s.final_time = j.value("final_time", 1e-1);
  s.picard_iterations = j.value("picard_iterations", 0);
  s.picard_tol = j.value("picard_tol", 1e-10);
  s.solver = j.value("solver", "gmres");
  s.preconditioner = j.value("preconditioner", "bjacobi");
  s.rtol = j.value("rtol", 1e-10);
  s.max_iterations = j.value("max_iterations", 1000);
  s.output_path = j.value("output_path", "output/fisher_kolmogorov_new/");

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
    abortRun("'d_ext' (or 'diffusion') must be > 0 and 'd_axn' >= 0.");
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
    abortRun("'seed_sigma' must be > 0.");
  }
  if (s.time_step <= 0.0 || s.final_time < s.time_step) {
    abortRun("'time_step' must be > 0 and <= 'final_time'.");
  }
  if (s.picard_iterations < 0 || s.picard_tol <= 0.0) {
    abortRun("'picard_iterations' must be >= 0 and 'picard_tol' > 0.");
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
    pcout << " (wave_direction " << s.wave_direction.transpose()
          << ", wave_position " << s.wave_position << ")";
  } else if (s.problem == "seed") {
    pcout << " (seed_center " << s.seed_center.transpose() << ", seed_sigma "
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
        << s.rtol << ")\n"
        << "- output_path: " << s.output_path << std::endl;
}

}  // namespace internal

// Usage: fk_main <settings.json> [order] [mesh_file]
inline SimulationSettings parseSimulationSettings(int argc, char* argv[]) {
  const json j = internal::readJson(argc > 1 ? argv[1] : "./settings.json");
  SimulationSettings s;
  internal::parseCommon(j, argc, argv, "travelling_wave", s);
  s.mesh_file = argc > 3 ? std::string(argv[3]) : j.value("mesh_file", "");
  s.output_interval = j.value("output_interval", 10);
  s.vtu_min_subcells = j.value("vtu_min_subcells", 10);

  if (s.mesh_file.empty()) {
    abortRun("'mesh_file' must be set in the settings file.");
  }
  if (s.output_interval < 1 || s.vtu_min_subcells < 1) {
    abortRun("'output_interval' and 'vtu_min_subcells' must be >= 1.");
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
  s.mesh_files = j.value("mesh_files", std::vector<std::string>{});
  const json cartesian = j.value("cartesian_mesh", json::object());
  s.cartesian_n_start = cartesian.value("n_start", 2);
  s.cartesian_n_levels = cartesian.value("n_levels", 4);
  s.cartesian_simplex = cartesian.value("simplex", false);

  if (s.problem == "seed") {
    abortRun("the convergence study needs an exact solution, not 'seed'.");
  }
  if (s.mesh_files.empty() &&
      (s.cartesian_n_start < 1 || s.cartesian_n_levels < 1)) {
    abortRun("'cartesian_mesh': 'n_start' and 'n_levels' must be >= 1.");
  }
  // ParallelMesh needs more cells than ranks
  if (s.mesh_files.empty() &&
      std::pow(s.cartesian_n_start, dim) <= vulpes::mpi::size()) {
    abortRun(
        "'cartesian_mesh': the coarsest mesh must have more cells (n_start^" +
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
  abortRun(
      "unknown preconditioner '" + name +
      "'. Available: none, jacobi, bjacobi, asm, boomeramg, mumps.");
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

#endif  // VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_SETTINGS_HPP_
