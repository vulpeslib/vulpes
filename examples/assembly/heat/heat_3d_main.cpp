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
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <filesystem>
#include <iostream>
#include <vector>

#include "examples/assembly/heat/heat_assembly.hpp"
#include "examples/assembly/heat/heat_common.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/timeintegration/cranknicolson_generalized.hpp"
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 3;
using Mesh3D = geometry::Mesh3D<real_t, index_t>;

auto getCartesianMeshes3D(index_t n_lvls, bool tet) {
  std::vector<Mesh3D> meshes;
  index_t n = 2;
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh3d::rect_cuboid<real_t, index_t>(
        {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, {n, n, n}, tet));
    n = std::round(double(n) * std::pow(2.0, 1.0 / 3.0));
  }
  return meshes;
}

auto getPolyMeshes3D(const std::string& base_path) {
  std::vector<Mesh3D> meshes;
  for (index_t nel : {48, 384, 1296, 3072}) {
    meshes.push_back(geometry::mesh3d::readVTU<real_t, index_t>(
        base_path + "mesh_tet_" + std::to_string(nel) + "p.vtu"));
  }
  return meshes;
}

struct ProbInfo {
  double errL2;
  double errDG;
  double h;
};

ProbInfo solveAndComputeError(
    const heat_example::HeatConfigResolved& cfg,
    const Mesh3D& mesh,
    std::size_t mesh_index) {
  HeatDgAssembly<dim, Mesh3D> assembly(mesh, cfg.order);
  assembly.setCellCache(cfg.cell_cache);
  assembly.assemble();

  // Linear problem: no linearization, the LHS is factorized only once
  timeintegration::CrankNicolsonGeneralized time_stepper(
      cfg.time_step, 0.0, cfg.final_time, assembly.getStiffnessMatrix(),
      assembly.getMassMatrix(), assembly.getInitialCondition(),
      assembly.getForceFunc());
  time_stepper.setSolverType(
      la::LinearSolver::PrecondOnly, la::LinearSolver::LU);

  while (time_stepper.time() < time_stepper.finalTime()) {
    time_stepper.step();
  }
  pcout << "Final time: " << time_stepper.time() << std::endl;

  const auto& uh = time_stepper.getSolution();
  assembly.setTime(time_stepper.time());

  const auto errL2 = assembly.computeL2ErrorMatrix(uh);
  const auto errDG = assembly.computeDGError(uh);

  if (cfg.export_vtk) {
    std::filesystem::create_directories(cfg.output_path);
    const std::string stem = "heat_3d_p" + std::to_string(cfg.order) + "_" +
                             cfg.mesh_kind + "_" + std::to_string(mesh_index);
    geometry::MeshExporter exporter(mesh);
    exporter.attachVertexData(
        "u_h", postprocessing::projectSolution(
                   assembly.getContext().dof_handler,
                   assembly.getContext().cell_manager, uh));
    exporter.save(cfg.output_path + "/" + stem + ".vtu");
  }

  double h = 0;
  for (const auto& cell_ptr : assembly.getContext().cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  return ProbInfo{.errL2 = errL2, .errDG = errDG, .h = h};
}

int main(int argc, char** argv) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc > 1 && heat_example::detail::isHelpFlag(argv[1])) {
    heat_example::printUsage3D(argv[0]);
    return 0;
  }

  heat_example::HeatConfig config;
  config.time_step = 1e-3;
  const auto cfg = heat_example::parseHeatParameters(argc, argv, config);

  pcout << "Running Heat 3D with parameters:" << std::endl;
  pcout << "  order:      " << cfg.order << std::endl;
  pcout << "  n_lvls:     " << cfg.n_lvls << std::endl;
  pcout << "  mesh_kind:  " << cfg.mesh_kind << std::endl;
  pcout << "  time_step:  " << cfg.time_step << std::endl;
  pcout << "  final_time: " << cfg.final_time << std::endl;
  pcout << "  output:     " << cfg.output_path << std::endl;
  pcout << "  cell_cache: " << (cfg.cell_cache ? "true" : "false") << std::endl;

  const auto get_meshes = [&]() {
    if (cfg.mesh_kind == "tet") {
      return getCartesianMeshes3D(cfg.n_lvls, true);
    }
    if (cfg.mesh_kind == "hexa" || cfg.mesh_kind == "cart") {
      return getCartesianMeshes3D(cfg.n_lvls, false);
    }
    if (cfg.mesh_kind == "poly") {
      return getPolyMeshes3D(vulpes::getVulpesRoot() + "/test/data/mesh/");
    }
    std::cout << "ERROR: unknown mesh kind '" << cfg.mesh_kind << "'\n";
    heat_example::printMeshKindOptions3D();
    std::exit(-1);
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors, DG_errors, h_vec;

  pcout << "Solving with P" << cfg.order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); ++i) {
    const auto info = solveAndComputeError(cfg, meshes[i], i);
    L2_errors.push_back(info.errL2);
    DG_errors.push_back(info.errDG);
    h_vec.push_back(info.h);
    pcout << "Mesh " << i + 1 << ": h=" << info.h << "  L2=" << info.errL2
          << "  DG=" << info.errDG << std::endl;
  }

  if (meshes.size() > 1) {
    postprocessing::printConvergenceTable(
        h_vec, {{"L2_matrix", L2_errors}, {"DG", DG_errors}}, cfg.output_path,
        "convergence_3d_p" + std::to_string(cfg.order) + "_" + cfg.mesh_kind);
  }

  Profiler::print();
  return 0;
}
