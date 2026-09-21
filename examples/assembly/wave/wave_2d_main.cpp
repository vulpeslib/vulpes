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

// Author: Andrea Cassarà <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

#include <nlohmann/json.hpp>

#include "examples/assembly/wave/wave_assembly.hpp"
#include "examples/assembly/wave/wave_common.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/mesher.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/timeintegration/leapfrog.hpp"  // Leapfrog time integration for the wave equation
#include "vulpes/utils/env.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

using namespace vulpes;
using real_t = double;
using index_t = int32_t;
constexpr std::size_t dim = 2;
using Mesh2D = geometry::Mesh2D<real_t, index_t>;

double getMinMeshDiameter(const WaveDgAssembly<dim, Mesh2D>& assembly) {
  double h_min = std::numeric_limits<double>::max();
  for (const auto& cell_ptr : assembly.getContext().cell_manager.getCells()) {
    h_min = std::min(h_min, cell_ptr->diameter());
  }
  return h_min;
}

double getCFLnumber(
    const WaveDgAssembly<dim, Mesh2D>& assembly,
    const wave_example::WaveConfig& cfg) {
  const double c =
      test_cases::get_test_case(cfg.test_number).c_propagation_speed;
  if (cfg.use_cfl) {
    return cfg.cfl_number;
  } else {
    const double h = getMinMeshDiameter(assembly);
    return cfg.time_step * c * (cfg.order * cfg.order) / h;
  }
}

double getTimeStep(
    const WaveDgAssembly<dim, Mesh2D>& assembly,
    const wave_example::WaveConfig& cfg) {
  const double c =
      test_cases::get_test_case(cfg.test_number).c_propagation_speed;
  if (cfg.use_cfl) {
    const double h = getMinMeshDiameter(assembly);
    return cfg.cfl_number * h / (c * cfg.order * cfg.order);
  } else {
    return cfg.time_step;
  }
}

auto getPolyMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "",
    bool only_final = false) {
  const std::string path =
      base_path.empty() ? vulpes::getVulpesRoot() + "/test/data/" : base_path;
  std::vector<Mesh2D> meshes;
  index_t nel = 8;
  if (only_final) {
    for (index_t lvl = 1; lvl < n_lvls; ++lvl) {
      nel *= 2;
    }
    return std::vector<Mesh2D>{geometry::mesh2d::read<real_t, index_t>(
        path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk")};
  }
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::read<real_t, index_t>(
        path + "mesh/Mesh_P_" + std::to_string(nel) + ".vtk"));
    nel *= 2;
  }
  return meshes;
}

auto getCircularMeshes2D(index_t n_lvls, bool only_final = false) {
  std::vector<Mesh2D> meshes;
  index_t n = 16;
  const index_t first_level = only_final && n_lvls > 0 ? n_lvls - 1 : 0;
  for (index_t lvl = 0; lvl < first_level; ++lvl) {
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  if (only_final) {
    const auto circle =
        geometry::dist2d::CircleDistance<real_t>({0.0, 0.0}, 1.0);
    const auto [mesh, centroids] = geometry::polymesher::mesh(circle, n, {});
    return std::vector<Mesh2D>{mesh};
  }
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    const auto circle =
        geometry::dist2d::CircleDistance<real_t>({0.0, 0.0}, 1.0);
    const auto [mesh, centroids] = geometry::polymesher::mesh(circle, n, {});
    meshes.push_back(mesh);
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  return meshes;
}

auto getCartesianMeshes2D(index_t n_lvls, bool tria, bool only_final = false) {
  std::vector<Mesh2D> meshes;
  index_t n = 2;
  const index_t first_level = only_final && n_lvls > 0 ? n_lvls - 1 : 0;
  for (index_t lvl = 0; lvl < first_level; ++lvl) {
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  if (only_final) {
    return std::vector<Mesh2D>{geometry::mesh2d::rectangle<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria)};
  }
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::rectangle<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria));
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  return meshes;
}

auto getCartesianMeshesPeriodic2D(
    index_t n_lvls,
    bool tria,
    bool x_periodic,
    bool y_periodic,
    bool only_final = false) {
  std::vector<Mesh2D> meshes;
  // Periodic or biperiodic meshes can't handle less than 3 divisions in each
  // direction!
  index_t n = x_periodic || y_periodic ? 3 : 2;
  const index_t first_level = only_final && n_lvls > 0 ? n_lvls - 1 : 0;
  for (index_t lvl = 0; lvl < first_level; ++lvl) {
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  if (only_final) {
    return std::vector<Mesh2D>{
        geometry::mesh2d::rectangle_periodicV2<real_t, index_t>(
            {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria, x_periodic, y_periodic)};
  }
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    meshes.push_back(geometry::mesh2d::rectangle_periodicV2<real_t, index_t>(
        {0.0, 0.0}, {1.0, 1.0}, {n, n}, tria, x_periodic, y_periodic));
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }
  return meshes;
}

auto getPeriodicMeshes2D(
    index_t n_lvls,
    const std::string& base_path = "",
    bool only_final = false) {
  const std::string path =
      base_path.empty() ? vulpes::getVulpesRoot() + "/test/data/" : base_path;
  std::vector<Mesh2D> meshes;
  if (n_lvls > 8) {
    n_lvls = 8;
  }
  if (only_final) {
    return std::vector<Mesh2D>{geometry::mesh2d::read<real_t, index_t>(
        path + "mesh/mesh_periodic_p" + std::to_string(n_lvls) +
        "_voronoi.vtu")};
  }
  if (n_lvls > 0) {
    for (index_t lvl = 0; lvl <= n_lvls; ++lvl) {
      meshes.push_back(geometry::mesh2d::read<real_t, index_t>(
          path + "mesh/mesh_periodic_p" + std::to_string(lvl) +
          "_voronoi.vtu"));
    }
  } else {
    meshes.push_back(geometry::mesh2d::read<real_t, index_t>(
        path + "mesh_periodic_almost_squared.vtu"));
  }
  return meshes;
}

auto readVerticesFromFile(
    const std::string& mesh_path, size_t sampling_stride) {
  using json = nlohmann::json;

  std::filesystem::path resolved_path(mesh_path);
  if (resolved_path.is_relative() && !std::filesystem::exists(resolved_path)) {
    resolved_path =
        std::filesystem::path(vulpes::getVulpesRoot()) / resolved_path;
  }

  std::ifstream file(resolved_path);
  if (!file.is_open()) {
    std::cerr << "ERROR: Could not open the file: " << resolved_path
              << std::endl;
    return std::vector<geometry::Point<real_t, 2>>{};
  }

  try {
    const auto document = json::parse(file);
    const auto& features = document.at("features");
    if (features.empty()) {
      std::cerr << "ERROR: GeoJSON contains no features." << std::endl;
      return std::vector<geometry::Point<real_t, 2>>{};
    }

    const auto& geojson_geometry = features.at(0).at("geometry");
    if (geojson_geometry.at("type") != "Polygon") {
      std::cerr << "ERROR: Only GeoJSON Polygon geometries are supported."
                << std::endl;
      return std::vector<geometry::Point<real_t, 2>>{};
    }

    const auto& ring = geojson_geometry.at("coordinates").at(0);
    std::vector<geometry::Point<real_t, 2>> source_vertices;
    source_vertices.reserve(ring.size());
    const auto crs_name = document.value("crs", nlohmann::json::object())
                              .value("properties", nlohmann::json::object())
                              .value("name", "");
    const bool is_epsg4326 = crs_name.find("4326") != std::string::npos;

    for (const auto& coordinate : ring) {
      if (!coordinate.is_array() || coordinate.size() < 2) {
        std::cerr << "ERROR: Invalid coordinate in GeoJSON polygon."
                  << std::endl;
        return std::vector<geometry::Point<real_t, 2>>{};
      }
      source_vertices.push_back(
          {coordinate.at(0).get<real_t>(), coordinate.at(1).get<real_t>()});
    }

    // GeoJSON normally repeats the first coordinate at the end of a ring.
    if (source_vertices.size() > 1 &&
        source_vertices.front()[0] == source_vertices.back()[0] &&
        source_vertices.front()[1] == source_vertices.back()[1]) {
      source_vertices.pop_back();
    }

    std::vector<geometry::Point<real_t, 2>> vertices;
    vertices.reserve(source_vertices.size());
    if (is_epsg4326) {
      real_t reference_longitude = 0.0;
      real_t reference_latitude = 0.0;
      for (const auto& vertex : source_vertices) {
        reference_longitude += vertex[0];
        reference_latitude += vertex[1];
      }
      reference_longitude /= source_vertices.size();
      reference_latitude /= source_vertices.size();

      const real_t meters_per_degree_latitude = 110540.0;
      const real_t meters_per_degree_longitude =
          111320.0 * std::cos(reference_latitude * M_PI / 180.0);
      for (const auto& vertex : source_vertices) {
        vertices.push_back(
            {(vertex[0] - reference_longitude) * meters_per_degree_longitude,
             (vertex[1] - reference_latitude) * meters_per_degree_latitude});
      }
    } else {
      vertices = std::move(source_vertices);
    }

    // Reduce only very detailed boundaries; keep small test polygons intact.
    // constexpr size_t sampling_stride = 15;
    if (vertices.size() > 100) {
      std::vector<geometry::Point<real_t, 2>> sampled_vertices;
      sampled_vertices.reserve(vertices.size() / sampling_stride + 1);
      for (size_t i = 0; i < vertices.size(); i += sampling_stride) {
        sampled_vertices.push_back(vertices[i]);
      }
      if (sampled_vertices.back()[0] != vertices.back()[0] ||
          sampled_vertices.back()[1] != vertices.back()[1]) {
        sampled_vertices.push_back(vertices.back());
      }
      vertices = std::move(sampled_vertices);
    }
    return vertices;
  } catch (const json::exception& error) {
    std::cerr << "ERROR: Invalid GeoJSON file: " << error.what() << std::endl;
    return std::vector<geometry::Point<real_t, 2>>{};
  }
}

std::vector<geometry::Point<real_t, 2>> NormalizeVertices(
    const std::vector<geometry::Point<real_t, 2>>& vertices) {
  if (vertices.empty()) {
    return {};
  }

  geometry::Point<real_t, 2> lower = vertices.front();
  for (const auto& vertex : vertices) {
    lower[0] = std::min(lower[0], vertex[0]);
    lower[1] = std::min(lower[1], vertex[1]);
  }

  std::vector<geometry::Point<real_t, 2>> translated_vertices;
  translated_vertices.reserve(vertices.size());
  for (const auto& vertex : vertices) {
    translated_vertices.push_back({vertex[0] - lower[0], vertex[1] - lower[1]});
  }
  return translated_vertices;
}

auto getPolygonalMesh(
    index_t n_lvls,
    const std::string& mesh_path,
    size_t sampling_stride,
    size_t max_iter,
    bool only_final = false) {
  if (mesh_path.empty()) {
    std::cout
        << "ERROR: mesh path is empty. Please provide a valid path to the "
           "polygonal mesh."
        << std::endl;
    return std::vector<Mesh2D>{};
  }

  auto vertices = readVerticesFromFile(mesh_path, sampling_stride);
  if (vertices.empty()) {
    std::cout << "ERROR: failed to read vertices from the provided mesh path."
              << std::endl;
    return std::vector<Mesh2D>{};
  }

  auto translated_vertices = NormalizeVertices(vertices);

  std::vector<Mesh2D> meshes;
  index_t n =
      std::max<index_t>(100, static_cast<index_t>(translated_vertices.size()));
  const geometry::dist2d::PolygonDistance<real_t> polygon(translated_vertices);
  if (only_final) {
    for (index_t lvl = 1; lvl < n_lvls; ++lvl) {
      n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
    }
    const auto [mesh, centroids] = geometry::polymesher::mesh(
        polygon, n, {},
        geometry::polymesher::PolyMesherParams<real_t>{.max_iter = max_iter});
    return std::vector<Mesh2D>{mesh};
  }
  for (index_t lvl = 0; lvl < n_lvls; ++lvl) {
    const auto [mesh, centroids] = geometry::polymesher::mesh(
        polygon, n, {},
        geometry::polymesher::PolyMesherParams<real_t>{.max_iter = max_iter});
    meshes.push_back(mesh);
    n = std::round(double(n) * std::pow(2.0, 1.0 / 2.0));
  }

  return meshes;
}

// Export the mesh to VTK format for visualization
void exportMeshVTK(
    const Mesh2D& mesh,
    const wave_example::WaveConfig& cfg,
    const std::string& mesh_kind,
    std::size_t mesh_level) {
  std::filesystem::create_directories(cfg.output_path);
  const std::string stem = "wave_2d_test" + std::to_string(cfg.test_number) +
                           "_" + mesh_kind + "_p" + std::to_string(cfg.order) +
                           "_mesh" + std::to_string(mesh_level);
  geometry::MeshExporter mesh_exp(mesh);
  mesh_exp.save(cfg.output_path + "/" + stem + "_mesh.vtu");
}

// Export the solution to VTK format for visualization (usable at each time
// step)
void exportSolutionVTK(
    const timeintegration::LeapfrogSolver& time_stepper,
    const WaveDgAssembly<dim, Mesh2D>& assembly,
    const Mesh2D& mesh,
    const wave_example::WaveConfig& cfg,
    const std::string& mesh_kind,
    std::size_t mesh_level) {
  const auto& uh =
      time_stepper
          .getSolution();  // No need to pass uh, it can be obtained here

  std::filesystem::create_directories(cfg.output_path);
  const std::string stem = "wave_2d_test" + std::to_string(cfg.test_number) +
                           "_" + mesh_kind + "_p" + std::to_string(cfg.order) +
                           "_mesh" + std::to_string(mesh_level);
  std::ostringstream oss;
  if (cfg.use_cfl) {
    oss << std::scientific << std::setprecision(0) << cfg.cfl_number;
  } else {
    oss << std::scientific << std::setprecision(0) << cfg.time_step;
  }
  const index_t step =
      std::round(time_stepper.time() / getTimeStep(assembly, cfg));
  geometry::MeshExporterSubmesh sub_exp(mesh, 10);
  const auto numerical_solution = postprocessing::projectSolutionSubmesh(
      sub_exp, assembly.getContext().dof_handler,
      assembly.getContext().cell_manager, uh);
  sub_exp.attachVertexData("u_h", numerical_solution);

  std::ostringstream step_oss;
  step_oss << std::setfill('0') << std::setw(4) << step;

  // Add exact solution for comparison
  datastructure::CrsMap<double, index_t> exact_solution;
  exact_solution.indices().push_back(0);
  for (const auto& vtk_grid : sub_exp.getVtkGrids()) {
    vtkPoints* points = vtk_grid->GetPoints();
    std::vector<double> cell_values(points->GetNumberOfPoints());
    for (vtkIdType point_id = 0; point_id < points->GetNumberOfPoints();
         ++point_id) {
      double point[3];
      points->GetPoint(point_id, point);
      cell_values[point_id] = assembly.evaluateExactSolution(
          point[0], point[1], time_stepper.time());
    }
    exact_solution.pushBack(cell_values);
  }
  sub_exp.attachVertexData("u_exact", exact_solution);

  // Error as well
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

  geometry::VtuOptions vtk_options;
  vtk_options.data_mode = geometry::DataMode::Ascii;
  sub_exp.save(
      cfg.output_path + "/" + stem + (cfg.use_cfl ? "_cfl" : "_dt") +
          oss.str() + "_step" + step_oss.str() + ".vtu",
      vtk_options);
}

struct ProbInfo {
  double errL2;
  double errL2_integral;
  double errEnergy;
  double h;
  double h_min;
  double cfl;
  double dt;
};

ProbInfo solveAndComputeError(
    const wave_example::WaveConfig& cfg,
    const Mesh2D& mesh,
    const std::string& mesh_kind,
    std::size_t mesh_level) {
  WaveDgAssembly<dim, Mesh2D> assembly(
      mesh, cfg.order,
      test_cases::get_test_case(cfg.test_number).c_propagation_speed,
      cfg.test_number);
  assembly.assemble();

  const auto c2 = assembly.getWaveSpeed() * assembly.getWaveSpeed();
  la::SparseMatrix scaled_stiff(assembly.getStiffnessMatrix(), MAT_COPY_VALUES);
  scaled_stiff.addScaledMatrix(
      assembly.getStiffnessMatrix(),
      -c2 - 1.0);  // Build the scaled stiffness matrix for the leapfrog solver

  const double time_step = getTimeStep(assembly, cfg);

  timeintegration::LeapfrogSolver
      time_stepper(  // Leapfrog time integration for the wave equation
          time_step, 0.0, cfg.final_time, scaled_stiff,
          assembly.getMassMatrix(), assembly.getInitialCondition(),
          assembly.getInitialVelocity(), assembly.getForceFunc());

  if (cfg.export_vtk) {
    exportMeshVTK(mesh, cfg, mesh_kind, mesh_level);
    exportSolutionVTK(time_stepper, assembly, mesh, cfg, mesh_kind, mesh_level);
  }

  unsigned counter = 0;
  unsigned save_each = 10;  // Save a solution each number of steps

  while (time_stepper.time() < time_stepper.finalTime()) {
    time_stepper.step();

    if ((counter % save_each == 0) && cfg.export_vtk &&
        cfg.export_intermediate_steps) {
      exportSolutionVTK(
          time_stepper, assembly, mesh, cfg, mesh_kind, mesh_level);
    }
    counter++;
  }
  pcout << "Final time: " << time_stepper.time() << std::endl;

  const auto& uh = time_stepper.getSolution();
  const auto& vh = time_stepper.getVelocity();
  assembly.setTime(time_stepper.time());

  const auto errL2 = assembly.computeL2ErrorMatrix(uh);
  const auto errL2_int = assembly.computeL2Error(uh);
  const auto errEnergy = assembly.computeEnergyError(uh, vh);

  if (cfg.export_vtk &&
      !cfg.export_intermediate_steps) {  // Avoid saving the final step twice
    exportSolutionVTK(time_stepper, assembly, mesh, cfg, mesh_kind, mesh_level);
  }

  double h = 0;
  for (const auto& cell_ptr : assembly.getContext().cell_manager.getCells()) {
    h = std::max(h, cell_ptr->diameter());
  }

  return ProbInfo{
      .errL2 = errL2,
      .errL2_integral = errL2_int,
      .errEnergy = errEnergy,
      .h = h,
      .h_min = getMinMeshDiameter(assembly),
      .cfl = getCFLnumber(assembly, cfg),
      .dt = time_step};
}

int main(int argc, char** argv) {
  mpi::MpiHandle::init(&argc, &argv);

  if (argc > 1 && wave_example::detail::isHelpFlag(argv[1])) {
    wave_example::printUsage2D(argv[0]);
    return 0;
  }

  const auto cfg =
      wave_example::parseWaveParameters(argc, argv, "wave_2d_parameters.json");
  const auto& selected_test_case = test_cases::get_test_case(cfg.test_number);
  const std::string mesh_kind =
      cfg.mesh_kind == "default" ? selected_test_case.mesh_kind : cfg.mesh_kind;

  pcout << "Running Wave 2D with parameters:" << std::endl;
  pcout << "  test_number: " << cfg.test_number << std::endl;
  pcout << "  order:      " << cfg.order << std::endl;
  pcout << "  n_lvls:     " << cfg.n_lvls << std::endl;
  pcout << "  mesh_kind:  " << mesh_kind << std::endl;
  if (cfg.use_cfl) {
    pcout << "  CFL number: " << cfg.cfl_number << std::endl;
  } else {
    pcout << "  time_step:  " << cfg.time_step << std::endl;
  }
  pcout << "  final_time: " << cfg.final_time << std::endl;
  pcout << "  output:     " << cfg.output_path << std::endl;
  pcout << "  propagation speed: " << selected_test_case.c_propagation_speed
        << std::endl;

  auto mesh_path = selected_test_case.vertices_file;

  const auto get_meshes = [&]() {
    if (mesh_kind == "circle") {
      return getCircularMeshes2D(cfg.n_lvls, cfg.only_final);
    }
    if (mesh_kind == "tria") {
      return getCartesianMeshesPeriodic2D(
          cfg.n_lvls, true, false, false, cfg.only_final);
    }
    if (mesh_kind == "quad") {
      return getCartesianMeshesPeriodic2D(
          cfg.n_lvls, false, false, false, cfg.only_final);
    }
    if (mesh_kind == "poly") {
      return getPolyMeshes2D(cfg.n_lvls, "", cfg.only_final);
    }
    if (mesh_kind == "periodic") {
      return getPeriodicMeshes2D(cfg.n_lvls, "", cfg.only_final);
    }
    if (mesh_kind == "periodic_y") {
      return getCartesianMeshesPeriodic2D(
          cfg.n_lvls, false, false, true, cfg.only_final);
    }
    if (mesh_kind == "periodic_x") {
      return getCartesianMeshesPeriodic2D(
          cfg.n_lvls, false, true, false, cfg.only_final);
    }
    if (mesh_kind == "periodic_xy") {
      return getCartesianMeshesPeriodic2D(
          cfg.n_lvls, false, true, true, cfg.only_final);
    }
    if (mesh_kind == "polygonal") {
      return getPolygonalMesh(
          cfg.n_lvls, mesh_path,
          test_cases::get_test_case(cfg.test_number).sampling_stride,
          test_cases::get_test_case(cfg.test_number).max_iter, cfg.only_final);
    }
    std::cout << "ERROR: unknown mesh kind '" << mesh_kind << "'\n";
    wave_example::printMeshKindOptions2D();
    std::exit(-1);
  };

  const auto meshes = get_meshes();

  std::vector<double> L2_errors, L2_integral_errors, Energy_errors, h_vec;

  pcout << "Solving with P" << cfg.order << std::endl;

  for (std::size_t i = 0; i < meshes.size(); ++i) {
    // Skip intermediate meshes if only the final mesh is requested
    if (cfg.only_final && i != meshes.size() - 1) {
      continue;
    }

    // Solve the problem and compute errors for the current mesh
    const std::size_t mesh_level =
        cfg.only_final
            ? (mesh_kind == "periodic"
                   ? static_cast<std::size_t>(cfg.n_lvls)
                   : (cfg.n_lvls > 0 ? static_cast<std::size_t>(cfg.n_lvls - 1)
                                     : 0))
            : i;
    const auto info =
        solveAndComputeError(cfg, meshes[i], mesh_kind, mesh_level);
    L2_errors.push_back(info.errL2);
    L2_integral_errors.push_back(info.errL2_integral);
    Energy_errors.push_back(info.errEnergy);
    h_vec.push_back(info.h);

    // Show computed errors
    pcout << "Mesh " << i + 1 << ": h=" << info.h
          << "  h_min(CFL)=" << info.h_min << "  L2=" << info.errL2
          << "  L2_int=" << info.errL2_integral << "  Energy=" << info.errEnergy
          << std::endl;

    // Show timestep and CFL number
    pcout << " Time step: " << info.dt << std::endl;
    pcout << " CFL number: " << info.cfl << std::endl;

    // Show warning if CFL condition is violated
    if (info.cfl > 1.0) {
      pcout << "WARNING: CFL condition violated (CFL=" << info.cfl
            << " is larger than 1)\n";
    }
  }

  if (meshes.size() > 1 && !cfg.only_final) {
    postprocessing::printConvergenceTable(
        h_vec,
        {{"L2_matrix", L2_errors},
         {"L2_integral", L2_integral_errors},
         {"Energy", Energy_errors}},
        cfg.output_path,
        "convergence_2d_p" + std::to_string(cfg.order) + "_" + mesh_kind);
  }

  Profiler::print();
  return 0;
}
