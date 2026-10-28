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
// Single simulation of the (modified) Fisher-Kolmogorov equation
//   du/dt - div(D grad u) - R(u) = f   in Omega x (0, T]
// on a distributed polyhedral mesh read from 'mesh_file' (e.g. a brain
// mesh, lengths in mm and time in years). Model and dimension are selected
// at compile time (fk_config.hpp), the problem data by 'problem'
// (fk_physics.hpp), the discretisation is in fk_assembly.hpp.
// ========================================
//
// Usage:
//   mpirun -n <N> fk_main <settings.json> [order] [mesh_file]
// The optional arguments override the values in the settings file.
// Every 'output_interval' steps (and at the final time) the solution is
// written to <output_path>/<model>_u_<step>.pvtu (fields u_h and, with an
// exact solution, u_exact and the pointwise error = u_h - u_exact, both
// evaluated at the exported vertices); the L2 error is appended to
// <output_path>/<model>_error_p<order>.csv. The time history of the total
// amount of protein int_Omega u and of the mean concentration (every step)
// is written to <output_path>/<model>_history_p<order>.csv.
// <model> is fk_2d, fk_3d, mfk_2d or mfk_3d.
// ========================================

#include <mpi.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "examples/assembly/fisher-kolmogorov/fk_assembly.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_config.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_physics.hpp"
#include "examples/assembly/fisher-kolmogorov/fk_settings.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"

using namespace vulpes;
using namespace fk_example;

namespace {

// Opens a CSV file on rank 0 and writes its header
std::ofstream openCsv(const std::string& path, const std::string& header) {
  std::ofstream csv;
  if (mpi::root()) {
    csv.open(path);
    if (!csv.is_open()) {
      std::cerr << "WARNING: could not write " << path << std::endl;
    } else {
      csv << header << "\n" << std::setprecision(12);
    }
  }
  return csv;
}

std::string outputFile(const SimulationSettings& s, const std::string& name) {
  return (std::filesystem::path(s.output_path) / name).string();
}

void simulate(const ParallelMeshType& mesh, const SimulationSettings& s) {
  pcout << "Creating FE space and weak forms" << std::endl;
  DGContext ctx(mesh, s.order);
  pcout << "Number of dofs: " << ctx.dof_handler.ndofsGlobal() << std::endl;

  const MeshInfo info = computeMeshInfo(mesh, ctx);
  pcout << "Mesh bounding box: [" << info.bb_min.transpose() << "] - ["
        << info.bb_max.transpose() << "]\n"
        << "Mesh volume: " << info.volume << ", mesh diameter: " << info.h
        << std::endl;
  if (s.problem == "seed" &&
      countCellBoxesContaining(mesh, ctx, s.seed_center) == 0) {
    pcout << "WARNING: the seed center is outside the mesh, the initial "
             "condition is only the tail of the Gaussian."
          << std::endl;
  }

  const FKPhysics physics(s, info.bb_min, info.bb_max);
  physics.printInfo();
  const bool exact = physics.hasExactSolution();

  FKAssembly assembly(mesh, ctx, physics, s);
  assembly.assembleStatic();

  la::Vector u0(ctx.dof_handler);
  assembly.projectInitialCondition(u0);

  FKTimeStepper time_stepper(assembly, s, u0);

  if (mpi::root()) {
    std::filesystem::create_directories(s.output_path);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  const std::string tag = modelTag();
  const std::string order_str = std::to_string(s.order);
  const std::string err_csv_path =
      outputFile(s, tag + "_error_p" + order_str + ".csv");
  std::ofstream err_csv;
  if (exact) {
    err_csv =
        openCsv(err_csv_path, "step,time,front_position,err_L2,err_L2_rel");
  }
  const std::string csv_path =
      outputFile(s, tag + "_history_p" + order_str + ".csv");
  std::ofstream csv =
      openCsv(csv_path, "step,time,total_amount,mean_concentration");

  const auto export_solution = [&](const la::Vector& uh, index_t step,
                                   double t) {
    std::ostringstream name;
    name << tag << "_u_" << std::setw(5) << std::setfill('0') << step
         << ".pvtu";
    const std::string vtu_path = outputFile(s, name.str());
    pcout << "Writing " << vtu_path << std::endl;
    geometry::MeshExporterSubmesh exporter(
        mesh, static_cast<std::size_t>(s.vtu_min_subcells));
    auto uh_vtx = postprocessing::projectSolutionSubmesh(
        exporter, ctx.dof_handler, ctx.cell_manager, uh);
    if (exact) {
      // Exact solution evaluated at the vertices of the exported submesh (the
      // physical points of every cell grid, in the same order as uh_vtx) and
      // pointwise error u_h - u_exact
      datastructure::CrsMap<double, index_t> uex_vtx;
      uex_vtx.indices().push_back(0);
      auto err_vtx = uh_vtx;
      std::vector<double> vals;
      const auto& grids = exporter.getVtkGrids();
      for (std::size_t c = 0; c < grids.size(); ++c) {
        vtkPoints* points = grids[c]->GetPoints();
        const auto n_pts = points->GetNumberOfPoints();
        vals.resize(n_pts);
        auto err_row = err_vtx[static_cast<index_t>(c)];
        for (vtkIdType i = 0; i < n_pts; ++i) {
          double pt[3];
          points->GetPoint(i, pt);
          vals[i] = physics.uExact(Eigen::Map<const VectorD>(pt), t);
          err_row[i] -= vals[i];
        }
        uex_vtx.pushBack(vals);
      }
      exporter.attachVertexData("u_exact", uex_vtx);
      exporter.attachVertexData("error", err_vtx);

      const double err_L2 = assembly.l2Error(uh, t);
      const double norm_L2 = assembly.l2NormExact(t);
      const double front = physics.frontPosition(t);
      pcout << "Step " << step << ", time " << t << ": L2 error = " << err_L2
            << " (relative " << err_L2 / norm_L2 << ")" << std::endl;
      if (err_csv.is_open()) {
        err_csv << step << "," << t << "," << front << "," << err_L2 << ","
                << err_L2 / norm_L2 << "\n";
        err_csv.flush();
      }
    }
    exporter.attachVertexData("u_h", uh_vtx);
    exporter.save(vtu_path);
  };

  const auto log_state = [&](const la::Vector& uh, index_t step, double t) {
    const double total = assembly.integral(uh);
    pcout << "Step " << step << ", time " << t << ": int u = " << total
          << ", mean concentration = " << total / info.volume << std::endl;
    if (csv.is_open()) {
      csv << step << "," << t << "," << total << "," << total / info.volume
          << "\n";
      csv.flush();
    }
  };

  log_state(u0, 0, 0.0);
  export_solution(u0, 0, 0.0);

  const index_t n_steps = nTimeSteps(s);
  pcout << "Time integration: " << n_steps << " steps" << std::endl;
  MPI_Barrier(MPI_COMM_WORLD);
  const auto time_loop_start = std::chrono::steady_clock::now();

  for (index_t step = 0; step < n_steps; ++step) {
    time_stepper.step();

    const index_t done = step + 1;
    log_state(time_stepper.solution(), done, time_stepper.time());
    if (done % s.output_interval == 0 || done == n_steps) {
      export_solution(time_stepper.solution(), done, time_stepper.time());
    }
  }
  const double time_loop_time = maxElapsedTime(time_loop_start);
  pcout << "Final time: " << time_stepper.time() << "\n"
        << "Time loop time (max over ranks): " << time_loop_time << " s"
        << std::endl;
  if (csv.is_open()) {
    std::cout << "History written to: " << csv_path << std::endl;
  }
  if (err_csv.is_open()) {
    std::cout << "Errors written to: " << err_csv_path << std::endl;
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  mpi::MpiHandle::init(&argc, &argv);

  const SimulationSettings s = parseSimulationSettings(argc, argv);

  const ParallelMeshType mesh = readMesh(s.mesh_file);
  pcout << "Number of cells: " << mesh.nEntity(dim) << std::endl;

  simulate(mesh, s);

  return 0;
}
