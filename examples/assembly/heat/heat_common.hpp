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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

// Shared configuration utilities for heat equation DG examples.
// Provides parameter structs and JSON+CLI parsers for 2D and 3D runs.

#ifndef VULPES_EXAMPLES_ASSEMBLY_HEAT_COMMON_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_HEAT_COMMON_HPP_

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace heat_example {

struct HeatConfig {
  std::optional<int> order;
  std::optional<int> n_lvls;
  std::optional<std::string> mesh_kind;
  std::string output_path = "output/heat";
  std::optional<double> time_step;
  double final_time = 1e-2;
  bool export_vtk = true;
  bool cell_cache = false;
};

struct HeatConfigResolved {
  HeatConfigResolved(
      int order_value,
      int n_lvls_value,
      const std::string& mesh_kind_value,
      const std::string& output_path_value,
      double time_step_value,
      double final_time_value,
      bool export_vtk_value,
      bool cell_cache_value)
      : order(order_value),
        n_lvls(n_lvls_value),
        mesh_kind(mesh_kind_value),
        output_path(output_path_value),
        time_step(time_step_value),
        final_time(final_time_value),
        export_vtk(export_vtk_value),
        cell_cache(cell_cache_value) {}

  int order;
  int n_lvls;
  std::string mesh_kind;
  std::string output_path;
  double time_step;
  double final_time;
  bool export_vtk;
  bool cell_cache;
};

inline void printMeshKindOptions2D() {
  std::cout
      << "Available 2D mesh kinds:\n"
      << "  tria     : structured triangular (Cartesian split)\n"
      << "  quad     : structured quadrilateral (Cartesian)\n"
      << "  poly     : polygonal meshes from test/data/mesh/Mesh_P_*.vtk\n"
      << "  periodic : periodic Voronoi meshes from test/data/mesh/\n"
      << std::endl;
}

inline void printMeshKindOptions3D() {
  std::cout << "Available 3D mesh kinds:\n"
            << "  tet        : structured tetrahedral\n"
            << "  hexa | cart: structured hexahedral (both names accepted)\n"
            << "  poly       : polyhedral from mesh files\n"
            << std::endl;
}

inline void printUsage2D(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " JSON [order] [n_lvls] [mesh_kind] [output_path] [time_step] "
         "[final_time] [export_vtk]\n"
      << "   or: " << prog
      << " order n_lvls mesh_kind [output_path] [time_step] [final_time] "
         "[export_vtk]\n\n"
      << "  JSON        Path to a JSON parameter file.\n"
      << "  order       Polynomial order >= 1\n"
      << "  n_lvls      Number of refinement levels\n"
      << "  mesh_kind   Mesh type\n"
      << "  output_path Output directory (default: output/heat)\n"
      << "  time_step   Crank-Nicolson time step\n"
      << "  final_time  Simulation end time (default: 1e-2)\n"
      << "  export_vtk  true | false | 1 | 0 (default: true)\n\n"
      << "CLI-only mode requires order, n_lvls, and mesh_kind. Arguments "
         "after\n"
      << "JSON override values loaded from the file. No JSON file is searched\n"
      << "for automatically.\n\n";
  printMeshKindOptions2D();
}

inline void printUsage3D(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " JSON [order] [n_lvls] [mesh_kind] [output_path] [time_step] "
         "[final_time] [export_vtk]\n"
      << "   or: " << prog
      << " order n_lvls mesh_kind [output_path] [time_step] [final_time] "
         "[export_vtk]\n\n"
      << "  JSON        Path to a JSON parameter file.\n"
      << "  order       Polynomial order >= 1\n"
      << "  n_lvls      Number of refinement levels\n"
      << "  mesh_kind   Mesh type\n"
      << "  output_path Output directory (default: output/heat)\n"
      << "  time_step   Crank-Nicolson time step\n"
      << "  final_time  Simulation end time (default: 1e-2)\n"
      << "  export_vtk  true | false | 1 | 0 (default: true)\n\n"
      << "CLI-only mode requires order, n_lvls, and mesh_kind. Arguments "
         "after\n"
      << "JSON override values loaded from the file. No JSON file is searched\n"
      << "for automatically.\n\n";
  printMeshKindOptions3D();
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

}  // namespace detail

inline HeatConfigResolved resolveHeatConfig(const HeatConfig& cfg) {
  if (!cfg.order.has_value()) {
    throw std::runtime_error("Missing parameter: order");
  }
  if (!cfg.n_lvls.has_value()) {
    throw std::runtime_error("Missing parameter: n_lvls");
  }
  if (!cfg.mesh_kind.has_value()) {
    throw std::runtime_error("Missing parameter: mesh_kind");
  }
  if (!cfg.time_step.has_value()) {
    throw std::runtime_error("Missing parameter: time_step");
  }

  return HeatConfigResolved{*cfg.order,      *cfg.n_lvls,    *cfg.mesh_kind,
                            cfg.output_path, *cfg.time_step, cfg.final_time,
                            cfg.export_vtk,  cfg.cell_cache};
}

// Load HeatConfig from an explicit JSON path or from CLI values.
// CLI order: order  n_lvls  mesh_kind  [output_path]  [time_step]
// [final_time]  [export_vtk]
inline HeatConfigResolved parseHeatParameters(
    int argc, char* argv[], HeatConfig cfg) {
  if (argc <= 1) {
    detail::fail(
        "no parameters provided; pass a JSON path or every required CLI "
        "parameter.");
  }

  if (!detail::endsWithJson(argv[1])) {
    if (argc < 4 || argc > 8) {
      detail::fail(
          "CLI mode requires: order n_lvls mesh_kind [output_path] "
          "[time_step] [final_time] [export_vtk].");
    }
    cfg.order = std::atoi(argv[1]);
    cfg.n_lvls = std::atoi(argv[2]);
    cfg.mesh_kind = argv[3];
    if (argc > 4) {
      cfg.output_path = argv[4];
    }
    if (argc > 5) {
      cfg.time_step = std::atof(argv[5]);
    }
    if (argc > 6) {
      cfg.final_time = std::atof(argv[6]);
    }
    if (argc > 7) {
      cfg.export_vtk = detail::parseBool(argv[7]);
    }
    return resolveHeatConfig(cfg);
  }

  if (argc > 9) {
    detail::fail("too many arguments after the JSON path.");
  }

  const std::string json_path = argv[1];
  const auto json = detail::loadJson(json_path);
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
  if (json.contains("export_vtk")) {
    cfg.export_vtk = json["export_vtk"].get<bool>();
  }
  if (json.contains("cell_cache")) {
    cfg.cell_cache = json["cell_cache"].get<bool>();
  }

  if (argc > 2) {
    cfg.order = std::atoi(argv[2]);
  }
  if (argc > 3) {
    cfg.n_lvls = std::atoi(argv[3]);
  }
  if (argc > 4) {
    cfg.mesh_kind = argv[4];
  }
  if (argc > 5) {
    cfg.output_path = argv[5];
  }
  if (argc > 6) {
    cfg.time_step = std::atof(argv[6]);
  }
  if (argc > 7) {
    cfg.final_time = std::atof(argv[7]);
  }
  if (argc > 8) {
    cfg.export_vtk = detail::parseBool(argv[8]);
  }

  std::cout << "Parameters loaded from: " << json_path << "\n";
  return resolveHeatConfig(cfg);
}

}  // namespace heat_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_HEAT_COMMON_HPP_
