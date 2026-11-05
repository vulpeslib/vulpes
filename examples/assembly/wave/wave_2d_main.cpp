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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <vtkPoints.h>

#include "examples/assembly/wave/wave_assembly.hpp"
#include "examples/assembly/wave/wave_common.hpp"
#include "examples/mesh/generation/polygon_utilities.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/mesher.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/timeintegration/leapfrog.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;
using Mesh2D = geometry::Mesh2D<real_t, index_t>;
using wave_example::TestCase;
using wave_example::WaveConfigResolved;

// Stable in all the test cases and meshes checked
constexpr double kCflWarning = 0.1;
constexpr double kDivergenceGrowthFactor = 1e5;
constexpr int kExitDiverged = 3;

// Sizes of the mesh levels, each one `growth` times the previous one, only the
// last one with only_final
std::vector<index_t> levelSizes(
    index_t first, double growth, index_t n_lvls, bool only_final) {
  std::vector<index_t> sizes;
  index_t n = first;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    if (!only_final || lvl == n_lvls - 1) {
      sizes.push_back(n);
    }
    n = std::round(double(n) * growth);
  }
  return sizes;
}

const double kSqrt2 = std::sqrt(2.0);

auto getPolyMeshes2D(index_t n_lvls, bool only_final) {
  const std::string path = vulpes::getVulpesRoot() + "/test/data/mesh/";
  std::vector<Mesh2D> meshes;
  for (const auto nel : levelSizes(8, 2.0, n_lvls, only_final)) {
    meshes.push_back(geometry::mesh2d::read<real_t, index_t>(
        path + "Mesh_P_" + std::to_string(nel) + ".vtk"));
  }
  return meshes;
}

auto getCartesianMeshes2D(index_t n_lvls, bool tria, bool only_final) {
  std::vector<Mesh2D> meshes;
  for (const auto n : levelSizes(2, kSqrt2, n_lvls, only_final)) {
    meshes.push_back(geometry::mesh2d::rectangle<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria));
  }
  return meshes;
}

auto getCartesianMeshesPeriodic2D(
    index_t n_lvls, bool x_periodic, bool y_periodic, bool only_final) {
  std::vector<Mesh2D> meshes;
  // A periodic direction needs at least 3 divisions
  for (const auto n : levelSizes(3, kSqrt2, n_lvls, only_final)) {
    meshes.push_back(geometry::mesh2d::rectangle_periodic<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, false, x_periodic, y_periodic));
  }
  return meshes;
}

auto getPeriodicMeshes2D(index_t n_lvls, bool only_final) {
  const std::string path = vulpes::getVulpesRoot() + "/test/data/mesh/";
  const index_t last_lvl = std::min<index_t>(n_lvls, 8);
  std::vector<Mesh2D> meshes;
  for (index_t lvl = only_final ? last_lvl : 0; lvl <= last_lvl; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<real_t, index_t>(
        path + "mesh_periodic_p" + std::to_string(lvl) + "_voronoi.vtu"));
  }
  return meshes;
}

auto getCircularMeshes2D(index_t n_lvls, bool only_final) {
  std::vector<Mesh2D> meshes;
  const geometry::dist2d::CircleDistance<real_t> circle({0.0, 0.0}, 1.0);
  for (const auto n : levelSizes(16, kSqrt2, n_lvls, only_final)) {
    const auto [mesh, centroids] = geometry::vulpoly::mesh(circle, n, {});
    meshes.push_back(mesh);
  }
  return meshes;
}

auto getPolygonalMeshes2D(
    const TestCase& test_case, index_t n_lvls, bool only_final) {
  auto vertices = polygon_utilities::sampleVertices(
      polygon_utilities::readGeoJson(
          vulpes::getVulpesRoot() + "/" + test_case.vertices_file),
      test_case.sampling_stride);
  polygon_utilities::translateToOrigin(vertices);

  std::vector<Mesh2D> meshes;
  const index_t first = std::max<index_t>(100, vertices.size());
  for (const auto n : levelSizes(first, kSqrt2, n_lvls, only_final)) {
    meshes.push_back(
        polygon_utilities::meshPolygon(vertices, n, test_case.max_iter));
  }
  return meshes;
}

std::vector<Mesh2D> getMeshes(
    const WaveConfigResolved& cfg,
    const TestCase& test_case,
    const std::string& mesh_kind) {
  const index_t n_lvls = cfg.n_lvls;
  const bool only_final = cfg.only_final;
  if (mesh_kind == "tria") {
    return getCartesianMeshes2D(n_lvls, true, only_final);
  }
  if (mesh_kind == "quad") {
    return getCartesianMeshes2D(n_lvls, false, only_final);
  }
  if (mesh_kind == "poly") {
    return getPolyMeshes2D(n_lvls, only_final);
  }
  if (mesh_kind == "periodic") {
    return getPeriodicMeshes2D(n_lvls, only_final);
  }
  if (mesh_kind == "periodic_x") {
    return getCartesianMeshesPeriodic2D(n_lvls, true, false, only_final);
  }
  if (mesh_kind == "periodic_y") {
    return getCartesianMeshesPeriodic2D(n_lvls, false, true, only_final);
  }
  if (mesh_kind == "periodic_xy") {
    return getCartesianMeshesPeriodic2D(n_lvls, true, true, only_final);
  }
  if (mesh_kind == "circle") {
    return getCircularMeshes2D(n_lvls, only_final);
  }
  if (mesh_kind == "polygonal") {
    return getPolygonalMeshes2D(test_case, n_lvls, only_final);
  }
  std::cout << "ERROR: unknown mesh kind '" << mesh_kind << "'\n";
  wave_example::printMeshKindOptions2D();
  std::exit(-1);
}

// Everything needed to name and write the output of one run
struct ExportInfo {
  const WaveConfigResolved& cfg;
  const TestCase& test_case;
  const Mesh2D& mesh;
  std::string stem;
  double time_step;
};

void exportSolutionVTK(
    const ExportInfo& info,
    const WaveDgAssembly<dim, Mesh2D>& assembly,
    const la::Vector& uh,
    double time,
    index_t step) {
  geometry::MeshExporterSubmesh sub_exp(info.mesh, 10);
  const auto numerical_solution = postprocessing::projectSolutionSubmesh(
      sub_exp, assembly.getContext().dof_handler,
      assembly.getContext().cell_manager, uh);
  sub_exp.attachVertexData("u_h", numerical_solution);

  if (info.test_case.has_exact_solution) {
    datastructure::CrsMap<double, index_t> exact_solution;
    exact_solution.indices().push_back(0);
    for (const auto& vtk_grid : sub_exp.getVtkGrids()) {
      vtkPoints* points = vtk_grid->GetPoints();
      std::vector<double> cell_values(points->GetNumberOfPoints());
      for (vtkIdType point_id = 0; point_id < points->GetNumberOfPoints();
           ++point_id) {
        double point[3];
        points->GetPoint(point_id, point);
        cell_values[point_id] =
            info.test_case.exact_solution(point[0], point[1], time);
      }
      exact_solution.pushBack(cell_values);
    }
    sub_exp.attachVertexData("u_exact", exact_solution);

    datastructure::CrsMap<double, index_t> error;
    error.indices().push_back(0);
    for (index_t cell_id = 0; cell_id < exact_solution.size(); ++cell_id) {
      std::vector<double> cell_error(exact_solution[cell_id].size());
      for (index_t point_id = 0;
           point_id < static_cast<index_t>(cell_error.size()); ++point_id) {
        cell_error[point_id] = numerical_solution[cell_id][point_id] -
                               exact_solution[cell_id][point_id];
      }
      error.pushBack(cell_error);
    }
    sub_exp.attachVertexData("u_error", error);
  }

  std::ostringstream parameter;
  parameter << (info.cfg.use_cfl ? "_cfl" : "_dt") << std::scientific
            << std::setprecision(0)
            << (info.cfg.use_cfl ? info.cfg.cfl_number : info.time_step);
  std::ostringstream step_name;
  step_name << std::setfill('0') << std::setw(6) << step;
  sub_exp.save(
      info.cfg.output_path + "/" + info.stem + parameter.str() + "_step" +
      step_name.str() + ".vtu");
}

struct ProbInfo {
  double errL2;
  double errL2_integral;
  double errEnergy;
  double h;
  double h_min;
  double cfl;
  double dt;
  bool diverged;
};

ProbInfo solveAndComputeError(
    const WaveConfigResolved& cfg,
    const TestCase& test_case,
    const Mesh2D& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_level) {
  WaveDgAssembly<dim, Mesh2D> assembly(mesh, cfg.order, test_case);
  assembly.setCellCache(cfg.cell_cache);
  assembly.assemble();

  double h = 0;
  double h_min = std::numeric_limits<double>::max();
  for (const auto& cell_ptr : assembly.getContext().cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
    h_min = std::min(h_min, cell_ptr->diameter());
  }

  const double c = test_case.c_propagation_speed;
  const double time_step =
      cfg.use_cfl ? cfg.cfl_number * h_min / (c * cfg.order * cfg.order)
                  : cfg.time_step;
  const double cfl = time_step * c * (cfg.order * cfg.order) / h_min;
  if (cfl > kCflWarning) {
    pcout << "WARNING: CFL number " << cfl << " above " << kCflWarning
          << ", the run may be unstable" << std::endl;
  }

  // M u'' + c^2 A u = F
  la::SparseMatrix scaled_stiff(assembly.getStiffnessMatrix(), MAT_COPY_VALUES);
  scaled_stiff.scale(c * c);

  timeintegration::LeapfrogSolver time_stepper(
      time_step, 0.0, cfg.final_time, scaled_stiff, assembly.getMassMatrix(),
      assembly.getInitialCondition(), assembly.getInitialVelocity(),
      assembly.getForceFunc());
  time_stepper.setSolverType(
      la::LinearSolver::PrecondOnly, la::LinearSolver::LU);

  const std::string stem = "wave_2d_test" + std::to_string(cfg.test_number) +
                           "_" + mesh_kind + "_p" + std::to_string(cfg.order) +
                           "_mesh" + std::to_string(mesh_level);
  const ExportInfo export_info{cfg, test_case, mesh, stem, time_step};
  if (cfg.export_vtk) {
    std::filesystem::create_directories(cfg.output_path);
    geometry::MeshExporter mesh_exp(mesh);
    mesh_exp.save(cfg.output_path + "/" + stem + "_mesh.vtu");
    exportSolutionVTK(
        export_info, assembly, assembly.getInitialCondition(), 0.0, 0);
  }

  const index_t snapshot_steps =
      cfg.snapshot_interval > 0.0
          ? std::max<index_t>(1, std::round(cfg.snapshot_interval / time_step))
          : 0;
  const double initial_norm = assembly.getInitialCondition().norm2();
  index_t step = 0;
  index_t last_snapshot = 0;
  bool diverged = false;
  while (time_stepper.time() < time_stepper.finalTime()) {
    time_stepper.step();
    ++step;
    const double norm = time_stepper.getSolution().norm2();
    if (!std::isfinite(norm) ||
        (initial_norm > 0.0 && norm > kDivergenceGrowthFactor * initial_norm)) {
      pcout << "\nWARNING: solution diverged at step " << step
            << " (t=" << time_stepper.time() << ", CFL number " << cfl
            << ") -- stopping time integration early." << std::endl;
      diverged = true;
      break;
    }
    if (cfg.export_vtk && snapshot_steps > 0 && step % snapshot_steps == 0) {
      exportSolutionVTK(
          export_info, assembly, time_stepper.getSolution(),
          time_stepper.time(), step);
      last_snapshot = step;
    }
  }
  pcout << "Final time: " << time_stepper.time() << std::endl;

  const auto& uh = time_stepper.getSolution();
  assembly.setTime(time_stepper.time());
  if (cfg.export_vtk && !diverged && last_snapshot != step) {
    exportSolutionVTK(export_info, assembly, uh, time_stepper.time(), step);
  }

  ProbInfo info{
      .errL2 = std::numeric_limits<double>::quiet_NaN(),
      .errL2_integral = std::numeric_limits<double>::quiet_NaN(),
      .errEnergy = std::numeric_limits<double>::quiet_NaN(),
      .h = h,
      .h_min = h_min,
      .cfl = cfl,
      .dt = time_step,
      .diverged = diverged};
  if (test_case.has_exact_solution && !diverged) {
    const auto vh = time_stepper.getVelocity();
    info.errL2 = assembly.computeL2ErrorMatrix(uh);
    info.errL2_integral = assembly.computeL2Error(uh);
    info.errEnergy = assembly.computeEnergyError(uh, vh);
  }
  return info;
}

int main(int argc, char** argv) {
  mpi::MpiHandle::init(&argc, &argv);
  // The meshes and the DoF numbering are serial: on more than one rank the
  // results would be wrong
  if (mpi::size() > 1) {
    if (mpi::root()) {
      std::cout << "ERROR: this example is serial, run it on one MPI rank"
                << std::endl;
    }
    return -1;
  }

  if (argc > 1 && wave_example::detail::isHelpFlag(argv[1])) {
    wave_example::printUsage2D(argv[0]);
    return 0;
  }

  const auto cfg = wave_example::parseWaveParameters(argc, argv);
  const auto& test_case = wave_example::getTestCase(cfg.test_number);
  const std::string mesh_kind =
      cfg.mesh_kind == "default" ? test_case.mesh_kind : cfg.mesh_kind;

  pcout << "Running Wave 2D with parameters:" << std::endl;
  pcout << "  test_number: " << cfg.test_number << " (" << test_case.name << ")"
        << std::endl;
  pcout << "  order:       " << cfg.order << std::endl;
  pcout << "  n_lvls:      " << cfg.n_lvls << std::endl;
  pcout << "  mesh_kind:   " << mesh_kind << std::endl;
  if (cfg.use_cfl) {
    pcout << "  CFL number:  " << cfg.cfl_number << std::endl;
  } else {
    pcout << "  time_step:   " << cfg.time_step << std::endl;
  }
  pcout << "  final_time:  " << cfg.final_time << std::endl;
  pcout << "  output:      " << cfg.output_path << std::endl;
  pcout << "  propagation speed: " << test_case.c_propagation_speed
        << std::endl;
  pcout << "  cell_cache:  " << (cfg.cell_cache ? "true" : "false")
        << std::endl;

  const auto meshes = getMeshes(cfg, test_case, mesh_kind);

  std::vector<double> L2_errors, L2_integral_errors, Energy_errors, h_vec;
  bool any_diverged = false;

  pcout << "Solving with P" << cfg.order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); ++i) {
    // The periodic meshes are numbered from 0 to n_lvls
    const std::size_t mesh_level =
        !cfg.only_final ? i : cfg.n_lvls - (mesh_kind == "periodic" ? 0 : 1);
    const auto info =
        solveAndComputeError(cfg, test_case, meshes[i], mesh_kind, mesh_level);
    any_diverged = any_diverged || info.diverged;
    L2_errors.push_back(info.errL2);
    L2_integral_errors.push_back(info.errL2_integral);
    Energy_errors.push_back(info.errEnergy);
    h_vec.push_back(info.h);

    pcout << "Mesh " << i + 1 << ": h=" << info.h
          << "  h_min(CFL)=" << info.h_min;
    if (test_case.has_exact_solution) {
      pcout << "  L2=" << info.errL2 << "  L2_int=" << info.errL2_integral
            << "  Energy=" << info.errEnergy;
    }
    pcout << std::endl;
    pcout << " Time step: " << info.dt << std::endl;
    pcout << " CFL number: " << info.cfl << std::endl;
  }

  if (test_case.has_exact_solution && meshes.size() > 1 && !any_diverged) {
    postprocessing::printConvergenceTable(
        h_vec,
        {{"L2_matrix", L2_errors},
         {"L2_integral", L2_integral_errors},
         {"Energy", Energy_errors}},
        cfg.output_path,
        "convergence_2d_test" + std::to_string(cfg.test_number) + "_p" +
            std::to_string(cfg.order) + "_" + mesh_kind);
  }

  Profiler::print();
  return any_diverged ? kExitDiverged : 0;
}
