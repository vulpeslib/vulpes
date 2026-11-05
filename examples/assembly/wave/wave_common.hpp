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
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Configuration utilities for the wave equation DG example.
// Provides the parameter structs and the JSON+CLI parser.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_COMMON_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_COMMON_HPP_

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "examples/assembly/wave/wave_test_cases.hpp"

namespace wave_example {

struct WaveConfig {
  std::optional<unsigned> test_number;
  std::optional<int> order;
  std::optional<int> n_lvls;
  std::string mesh_kind = "default";
  std::string output_path = "output/wave";
  std::optional<double> time_step;
  std::optional<double> final_time;
  double cfl_number = 0.1;
  bool use_cfl = false;
  bool only_final = false;
  bool export_vtk = true;
  double snapshot_interval = 0.0;
  bool cell_cache = false;
};

struct WaveConfigResolved {
  unsigned test_number;
  int order;
  int n_lvls;
  std::string mesh_kind;
  std::string output_path;
  double time_step;
  double final_time;
  double cfl_number;
  bool use_cfl;
  bool only_final;
  bool export_vtk;
  double snapshot_interval;
  bool cell_cache;
};

inline void printMeshKindOptions2D() {
  std::cout
      << "Available 2D mesh kinds:\n"
      << "  default    : the mesh kind of the test case\n"
      << "  tria       : structured triangular (Cartesian split)\n"
      << "  quad       : structured quadrilateral (Cartesian)\n"
      << "  poly       : polygonal meshes from test/data/mesh/Mesh_P_*.vtk\n"
      << "  periodic   : periodic Voronoi meshes from test/data/mesh/\n"
      << "  periodic_x : structured quadrilateral, periodic in x\n"
      << "  periodic_y : structured quadrilateral, periodic in y\n"
      << "  periodic_xy: structured quadrilateral, periodic in x and y\n"
      << "  circle     : Voronoi meshes of the unit disk\n"
      << "  polygonal  : Voronoi meshes of the polygon of the test case\n"
      << std::endl;
}

inline void printTestCases() {
  std::cout << "Test cases (id: name, boundary conditions, mesh kind):\n";
  for (const auto& test_case : testCases()) {
    std::cout << "  " << test_case.id << ": " << test_case.name << ", "
              << test_case.face_type << ", " << test_case.mesh_kind
              << (test_case.has_exact_solution ? "" : ", no exact solution")
              << "\n";
  }
  std::cout << std::endl;
}

inline void printUsage2D(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " JSON [test_number] [order] [n_lvls] [mesh_kind] [output_path] "
         "[time_step] [final_time] [export_vtk]\n"
      << "   or: " << prog
      << " test_number order n_lvls mesh_kind [output_path] [time_step] "
         "[final_time] [export_vtk]\n\n"
      << "  JSON        Path to a JSON parameter file.\n"
      << "  test_number Test case, see the list below\n"
      << "  order       Polynomial order >= 1\n"
      << "  n_lvls      Number of refinement levels\n"
      << "  mesh_kind   Mesh type\n"
      << "  output_path Output directory (default: output/wave)\n"
      << "  time_step   Leapfrog time step, ignored with use_cfl\n"
      << "  final_time  Simulation end time\n"
      << "  export_vtk  true | false | 1 | 0 (default: true)\n\n"
      << "CLI-only mode requires test_number, order, n_lvls, mesh_kind, "
         "time_step\nand final_time. Arguments after JSON override values "
         "loaded from the file.\nNo JSON file is searched for "
         "automatically.\n\n";
  printMeshKindOptions2D();
  printTestCases();
}

namespace detail {
[[noreturn]] inline void fail(const std::string& message) {
  std::cerr << "ERROR: " << message << "\n";
  std::exit(EXIT_FAILURE);
}

inline bool endsWithJson(const char* s) {
  const std::string str(s);
  return str.size() >= 5 && str.compare(str.size() - 5, 5, ".json") == 0;
}

inline bool isHelpFlag(const char* s) {
  const std::string str(s);
  return str == "-h" || str == "--help";
}

inline bool parseBool(const char* value) {
  const std::string str(value);
  if (str == "true" || str == "1") {
    return true;
  }
  if (str == "false" || str == "0") {
    return false;
  }
  fail("export_vtk must be one of: true, false, 1, 0.");
}

inline nlohmann::json loadJson(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    fail("unable to open JSON parameter file: " + path);
  }
  try {
    return nlohmann::json::parse(file);
  } catch (const nlohmann::json::exception& error) {
    fail("unable to parse JSON parameter file '" + path + "': " + error.what());
  }
}

// Positional values, from the first one on: test_number order n_lvls mesh_kind
// output_path time_step final_time export_vtk
inline void applyPositionalArguments(int count, char* args[], WaveConfig& cfg) {
  if (count > 0) {
    cfg.test_number = std::atoi(args[0]);
  }
  if (count > 1) {
    cfg.order = std::atoi(args[1]);
  }
  if (count > 2) {
    cfg.n_lvls = std::atoi(args[2]);
  }
  if (count > 3) {
    cfg.mesh_kind = args[3];
  }
  if (count > 4) {
    cfg.output_path = args[4];
  }
  if (count > 5) {
    cfg.time_step = std::atof(args[5]);
  }
  if (count > 6) {
    cfg.final_time = std::atof(args[6]);
  }
  if (count > 7) {
    cfg.export_vtk = parseBool(args[7]);
  }
}
}  // namespace detail

inline WaveConfigResolved resolveWaveConfig(const WaveConfig& cfg) {
  if (!cfg.test_number.has_value()) {
    throw std::runtime_error("Missing parameter: test_number");
  }
  if (!cfg.order.has_value() || *cfg.order < 1) {
    throw std::runtime_error("Missing parameter or below 1: order");
  }
  if (!cfg.n_lvls.has_value() || *cfg.n_lvls < 1) {
    throw std::runtime_error("Missing parameter or below 1: n_lvls");
  }
  if (!cfg.final_time.has_value()) {
    throw std::runtime_error("Missing parameter: final_time");
  }
  if (!cfg.use_cfl && !cfg.time_step.has_value()) {
    throw std::runtime_error("Missing parameter: time_step, or use_cfl");
  }
  // A time step of zero would never reach the final time
  const auto isPositive = [](double value) {
    return std::isfinite(value) && value > 0.0;
  };
  if (!cfg.use_cfl && !isPositive(*cfg.time_step)) {
    throw std::runtime_error("time_step must be positive and finite");
  }
  if (cfg.use_cfl && !isPositive(cfg.cfl_number)) {
    throw std::runtime_error("cfl_number must be positive and finite");
  }
  if (!std::isfinite(*cfg.final_time) || *cfg.final_time < 0.0) {
    throw std::runtime_error("final_time must be finite and not negative");
  }

  return WaveConfigResolved{
      .test_number = *cfg.test_number,
      .order = *cfg.order,
      .n_lvls = *cfg.n_lvls,
      .mesh_kind = cfg.mesh_kind,
      .output_path = cfg.output_path,
      .time_step = cfg.time_step.value_or(0.0),
      .final_time = *cfg.final_time,
      .cfl_number = cfg.cfl_number,
      .use_cfl = cfg.use_cfl,
      .only_final = cfg.only_final,
      .export_vtk = cfg.export_vtk,
      .snapshot_interval = cfg.snapshot_interval,
      .cell_cache = cfg.cell_cache};
}

// Load WaveConfig from an explicit JSON path or from CLI values, see
// printUsage2D.
inline WaveConfigResolved parseWaveParameters(int argc, char* argv[]) {
  WaveConfig cfg;
  if (argc <= 1) {
    detail::fail(
        "no parameters provided; pass a JSON path or every required CLI "
        "parameter.");
  }

  if (!detail::endsWithJson(argv[1])) {
    if (argc < 5 || argc > 9) {
      detail::fail(
          "CLI mode requires: test_number order n_lvls mesh_kind [output_path] "
          "[time_step] [final_time] [export_vtk].");
    }
    detail::applyPositionalArguments(argc - 1, argv + 1, cfg);
    return resolveWaveConfig(cfg);
  }

  if (argc > 10) {
    detail::fail("too many arguments after the JSON path.");
  }

  const std::string json_path = argv[1];
  const auto json = detail::loadJson(json_path);
  if (json.contains("test_number")) {
    cfg.test_number = json["test_number"].get<unsigned>();
  }
  if (json.contains("order")) {
    cfg.order = json["order"].get<int>();
  }
  if (json.contains("n_lvls")) {
    cfg.n_lvls = json["n_lvls"].get<int>();
  }
  if (json.contains("mesh_kind")) {
    cfg.mesh_kind = json["mesh_kind"].get<std::string>();
  }
  if (json.contains("output_path")) {
    cfg.output_path = json["output_path"].get<std::string>();
  }
  if (json.contains("time_step")) {
    cfg.time_step = json["time_step"].get<double>();
  }
  if (json.contains("final_time")) {
    cfg.final_time = json["final_time"].get<double>();
  }
  if (json.contains("cfl_number")) {
    cfg.cfl_number = json["cfl_number"].get<double>();
  }
  if (json.contains("use_cfl")) {
    cfg.use_cfl = json["use_cfl"].get<bool>();
  }
  if (json.contains("only_final")) {
    cfg.only_final = json["only_final"].get<bool>();
  }
  if (json.contains("export_vtk")) {
    cfg.export_vtk = json["export_vtk"].get<bool>();
  }
  if (json.contains("snapshot_interval")) {
    cfg.snapshot_interval = json["snapshot_interval"].get<double>();
  }
  if (json.contains("cell_cache")) {
    cfg.cell_cache = json["cell_cache"].get<bool>();
  }

  detail::applyPositionalArguments(argc - 2, argv + 2, cfg);

  std::cout << "Parameters loaded from: " << json_path << "\n";
  return resolveWaveConfig(cfg);
}

}  // namespace wave_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_COMMON_HPP_
