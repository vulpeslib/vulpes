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

// ========== WEAK FORM FORMULATION ==========
// Convergence study of the (modified) Fisher-Kolmogorov equation with exact
// solution ('problem': sine, linear or travelling_wave, see fk_physics.hpp)
// and Dirichlet data u = u_exact. Model and dimension are selected at
// compile time (fk_physics.hpp), the discretisation is in fk_assembly.hpp.
// ========================================
//
// Usage:
//   mpirun -n <N> fk_main_convergence <settings.json> [order]
// The problem is solved on every mesh in 'mesh_files' or, if not given, on
// the Cartesian meshes of the unit square / cube described by
// 'cartesian_mesh' {n_start, n_levels, simplex}. The mesh size h and the L2
// and H1-seminorm errors at the final time of each mesh are written to
// <output_path>/<model>_<problem>_p<order>.csv, together with the
// convergence table.
// ========================================

#include <mpi.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "examples/assembly/fisher-kolmogorov/fk_assembly.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_config.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_physics.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_settings.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

using namespace vulpes;
using namespace fk_example;

namespace {

struct ProbInfo {
  double h;
  std::size_t n_dofs;
  double errL2;
  double errL2rel;
  double errH1;
};

ProbInfo solveAndComputeError(
    const ParallelMeshType& mesh, const ConvergenceSettings& s) {
  pcout << "Creating FE space and weak forms" << std::endl;
  DGContext ctx(mesh, s.order);

  const MeshInfo info = computeMeshInfo(mesh, ctx);
  pcout << "Mesh bounding box: [" << info.bb_min.transpose() << "] - ["
        << info.bb_max.transpose() << "]" << std::endl;

  const FKPhysics physics(s, info.bb_min, info.bb_max);
  physics.printInfo();

  FKAssembly assembly(mesh, ctx, physics, s);
  assembly.assembleStatic();

  la::Vector u0(ctx.dof_handler);
  assembly.projectInitialCondition(u0);
  pcout << "L2 error of the initial projection: " << assembly.l2Error(u0, 0.0)
        << std::endl;

  FKTimeStepper time_stepper(assembly, s, u0);

  const index_t n_steps = nTimeSteps(s);
  pcout << "Time integration: " << n_steps << " steps" << std::endl;
  MPI_Barrier(MPI_COMM_WORLD);
  const auto time_loop_start = std::chrono::steady_clock::now();
  for (index_t step = 0; step < n_steps; ++step) {
    time_stepper.step();
  }
  const double time_loop_time = maxElapsedTime(time_loop_start);
  pcout << "Final time: " << time_stepper.time() << "\n"
        << "Time loop time (max over ranks): " << time_loop_time << " s"
        << std::endl;

  pcout << "Computing errors..." << std::endl;
  const double t = time_stepper.time();
  const auto& uh = time_stepper.solution();
  const double errL2 = assembly.l2Error(uh, t);
  return ProbInfo{
      .h = info.h,
      .n_dofs = static_cast<std::size_t>(ctx.dof_handler.ndofsGlobal()),
      .errL2 = errL2,
      .errL2rel = errL2 / assembly.l2NormExact(t),
      .errH1 = assembly.h1SemiError(uh, t)};
}

}  // namespace

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  const ConvergenceSettings s = parseConvergenceSettings(argc, argv);

  const std::size_t n_meshes = nConvergenceMeshes(s);
  std::vector<double> L2_errors;
  std::vector<double> H1_errors;
  std::vector<double> h_vec;
  std::vector<ProbInfo> infos;

  for (std::size_t i = 0; i < n_meshes; ++i) {
    pcout << "------------------------------------------------------\n"
          << "Solving mesh " << i + 1 << "/" << n_meshes << std::endl;
    // One mesh at a time, to keep the memory low
    const ParallelMeshType mesh = convergenceMesh(s, i);
    pcout << "Number of cells: " << mesh.nEntity(dim) << std::endl;
    MPI_Barrier(MPI_COMM_WORLD);

    const auto info = solveAndComputeError(mesh, s);

    L2_errors.push_back(info.errL2);
    H1_errors.push_back(info.errH1);
    h_vec.push_back(info.h);
    infos.push_back(info);

    pcout << "Mesh diameter: " << info.h << "\n"
          << "Number of dofs: " << info.n_dofs << "\n"
          << "L2 Error: " << info.errL2 << " (relative " << info.errL2rel
          << ")\n"
          << "H1 semi-norm Error: " << info.errH1 << std::endl;
  }

  const std::string stem =
      modelTag() + "_" + s.problem + "_p" + std::to_string(s.order);
  // printConvergenceTable prints and writes on the calling rank
  if (h_vec.size() > 1 && mpi::root()) {
    postprocessing::printConvergenceTable(
        h_vec, {{"L2", L2_errors}, {"H1", H1_errors}}, s.output_path,
        "convergence_" + stem);
  }

  if (mpi::root()) {
    std::filesystem::create_directories(s.output_path);
    const std::string csv_path =
        (std::filesystem::path(s.output_path) / (stem + ".csv")).string();
    std::ofstream csv(csv_path);
    if (!csv.is_open()) {
      std::cerr << "WARNING: could not write " << csv_path << std::endl;
    } else {
      csv << "mesh,h,n_dofs,L2,L2_rel,H1\n" << std::setprecision(12);
      for (std::size_t k = 0; k < infos.size(); ++k) {
        csv << convergenceMeshName(s, k) << "," << infos[k].h << ","
            << infos[k].n_dofs << "," << infos[k].errL2 << ","
            << infos[k].errL2rel << "," << infos[k].errH1 << "\n";
      }
      std::cout << "Results written to: " << csv_path << std::endl;
    }
  }

  return 0;
}
