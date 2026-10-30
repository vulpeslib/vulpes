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


// Shared configuration utilities for the two serial elasticity examples.
// Numerical weak forms and error integration remain in their CPP drivers.

#ifndef VULPES_EXAMPLES_ASSEMBLY_ELASTICITY_COMMON_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ELASTICITY_COMMON_HPP_

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace elasticity_example {

struct ElasticityConfig {
  std::optional<int> order;
  std::optional<int> n_lvls;
  std::optional<std::string> mesh_kind;
  std::string output_path = "output/elasticity";
};

struct ElasticityConfigResolved {
  int order;
  int n_lvls;
  std::string mesh_kind;
  std::string output_path;
};

inline void printMeshKindOptions2D() {
  std::cout << "Available 2D mesh kinds:\n"
            << "  sqr         : structured Cartesian square elements\n"
            << "  tria        : structured Cartesian triangular elements\n"
            << "  poly_meshes : imported polygons, 8 through 2048 cells "
               "(up to 9 levels)\n";
}

inline void printMeshKindOptions3D() {
  std::cout << "Available 3D mesh kinds:\n"
            << "  hexa       : structured Cartesian hexahedral elements\n"
            << "  tet        : structured Cartesian tetrahedral elements\n"
            << "  voro_cubes : imported Voronoi polyhedra, 64 through 4096 cells "
               "(up to 7 levels)\n";
}

inline void printUsage2D(const char* prog) {
  std::cout << "Usage: " << prog
            << " JSON [order] [n_lvls] [mesh_kind] [output_path]\n"
            << "   or: " << prog << " order n_lvls mesh_kind [output_path]\n\n"
            << "  JSON        Path to a JSON parameter file.\n"
            << "  order       Polynomial order >= 1\n"
            << "  n_lvls      Number of mesh levels >= 1\n"
            << "  mesh_kind   Mesh type (sqr, tria, poly_meshes)\n"
            << "  output_path Output directory (default: output/elasticity)\n\n"
            << "CLI-only mode requires order, n_lvls, and mesh_kind. Arguments "
               "after\n"
            << "JSON override values loaded from the file. No JSON file is "
               "searched\n"
            << "for automatically.\n\n";
  printMeshKindOptions2D();
}

inline void printUsage3D(const char* prog) {
  std::cout << "Usage: " << prog
            << " JSON [order] [n_lvls] [mesh_kind] [output_path]\n"
            << "   or: " << prog << " order n_lvls mesh_kind [output_path]\n\n"
            << "  JSON        Path to a JSON parameter file.\n"
            << "  order       Polynomial order >= 1\n"
            << "  n_lvls      Number of mesh levels >= 1\n"
            << "  mesh_kind   Mesh type (hexa, tet, voro_cubes)\n"
            << "  output_path Output directory (default: output/elasticity)\n\n"
            << "CLI-only mode requires order, n_lvls, and mesh_kind. Arguments "
               "after\n"
            << "JSON override values loaded from the file. No JSON file is "
               "searched\n"
            << "for automatically.\n\n";
  printMeshKindOptions3D();
}

namespace detail {
[[noreturn]] inline void fail(const std::string& message) {
  std::cerr << "ERROR: " << message << "\n";
  std::exit(EXIT_FAILURE);
}

inline bool endsWithJson(const char* arg) {
  const std::string str(arg);
  return str.size() >= 5 && str.compare(str.size() - 5, 5, ".json") == 0;
}

inline bool isHelpFlag(const char* arg) {
  const std::string str(arg);
  return str == "-h" || str == "--help";
}

inline nlohmann::json loadJson(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    fail("unable to open JSON parameter file: " + path);
  }
  try {
    return nlohmann::json::parse(file);
  } catch (const nlohmann::json::exception& e) {
    fail("unable to parse JSON parameter file '" + path + "': " + e.what());
  }
}

}  // namespace detail

inline ElasticityConfigResolved resolveElasticityConfig(
    const ElasticityConfig& cfg) {
  if (!cfg.order) {
    throw std::runtime_error("Missing parameter: order");
  }
  if (!cfg.n_lvls) {
    throw std::runtime_error("Missing parameter: n_lvls");
  }
  if (!cfg.mesh_kind) {
    throw std::runtime_error("Missing parameter: mesh_kind");
  }
  if (*cfg.order < 1 || *cfg.n_lvls < 1) {
    throw std::runtime_error("order and n_lvls must be positive integers");
  }
  return {*cfg.order, *cfg.n_lvls, *cfg.mesh_kind, cfg.output_path};
}

// Same CLI/JSON interface and positional overrides as lap_common.hpp.
inline ElasticityConfigResolved parseElasticityParameters(
    int argc, char* argv[]) {
  if (argc <= 1) {
    detail::fail(
        "no parameters provided; pass a JSON path or every required CLI "
        "parameter.");
  }

  ElasticityConfig cfg;
  if (!detail::endsWithJson(argv[1])) {
    if (argc < 4 || argc > 5) {
      detail::fail("CLI mode requires: order n_lvls mesh_kind [output_path].");
    }
    cfg.order = std::atoi(argv[1]);
    cfg.n_lvls = std::atoi(argv[2]);
    cfg.mesh_kind = argv[3];
    if (argc > 4) {
      cfg.output_path = argv[4];
    }
    return resolveElasticityConfig(cfg);
  }

  if (argc > 6) {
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
  std::cout << "Parameters loaded from: " << json_path << "\n";
  return resolveElasticityConfig(cfg);
}

}  // namespace elasticity_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ELASTICITY_COMMON_HPP_
