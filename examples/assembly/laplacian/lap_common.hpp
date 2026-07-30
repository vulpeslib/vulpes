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

// Shared configuration utilities for Laplacian DG examples.
// Provides parameter structs and JSON+CLI parsers for 2D, 3D, and MPI runs.

#ifndef VULPES_EXAMPLES_LAPLACIAN_LAP_COMMON_HPP_
#define VULPES_EXAMPLES_LAPLACIAN_LAP_COMMON_HPP_

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

namespace lap_example {

struct LapConfig {
  std::optional<int> order;
  std::optional<int> n_lvls;
  std::optional<std::string> mesh_kind;
  std::string output_path = "output/laplacian";
};

struct LapConfigResolved {
  LapConfigResolved(
      int order_value,
      int n_lvls_value,
      const std::string& mesh_kind_value,
      const std::string& output_path_value)
      : order(order_value),
        n_lvls(n_lvls_value),
        mesh_kind(mesh_kind_value),
        output_path(output_path_value) {}

  int order;
  int n_lvls;
  std::string mesh_kind;
  std::string output_path;
};

struct LapMpiConfig {
  std::optional<int> order;
  std::optional<std::string> mesh_kind;
  std::optional<int> nel;
  std::optional<int> dof_distrib_type;
  std::string mesh_file = "";
  std::string output_path = "output/laplacian";
};

struct LapMpiConfigResolved {
  LapMpiConfigResolved(
      int order_value,
      const std::string& mesh_kind_value,
      int nel_value,
      int dof_distrib_type_value,
      const std::string& mesh_file_value,
      const std::string& output_path_value)
      : order(order_value),
        mesh_kind(mesh_kind_value),
        nel(nel_value),
        dof_distrib_type(dof_distrib_type_value),
        mesh_file(mesh_file_value),
        output_path(output_path_value) {}

  int order;
  std::string mesh_kind;
  int nel;
  int dof_distrib_type;
  std::string mesh_file;
  std::string output_path;
};

inline void printMeshKindOptions2D() {
  std::cout
      << "Available 2D mesh kinds:\n"
      << "  tria             : structured cartesian triangular elements\n"
      << "  sqr              : structured cartesian square elements\n"
      << "  poly_meshes      : polygonal meshes from mesh/Mesh_P_*.vtk\n"
      << "  kway_kmeans      : agglomerated via k-means (direct k-way)\n"
      << "  kway_metis       : agglomerated via ParMETIS (direct k-way)\n"
      << "  bisect_metis     : ParMETIS bisect refinement sequence\n"
      << "  bisect_kmeans    : k-means bisect refinement sequence\n"
      << "  bisect_gnn       : GNN-based bisect refinement sequence\n"
      << "  rect_tri_periodic: periodic rectangular mesh, triangular elements\n"
      << "  rect_sq_periodic : periodic rectangular mesh, square elements\n"
      << "  voronoi_periodic : periodic Voronoi meshes in mesh/periodic/\n"
      << std::endl;
}

inline void printMeshKindOptions3D() {
  std::cout << "Available 3D mesh kinds:\n"
            << "  tet        : structured tetrahedral\n"
            << "  hexa | cart: structured hexahedral (both names accepted)\n"
            << "  poly       : tetrahedral from mesh files\n"
            << std::endl;
}

inline void printUsage2D(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " JSON [order] [n_lvls] [mesh_kind] [output_path]\n"
      << "   or: " << prog << " order n_lvls mesh_kind [output_path]\n\n"
      << "  JSON        Path to a JSON parameter file.\n"
      << "  order       Polynomial order >= 1\n"
      << "  n_lvls      Number of refinement levels\n"
      << "  mesh_kind   Mesh type\n"
      << "  output_path Output directory (default: output/laplacian)\n\n"
      << "CLI-only mode requires order, n_lvls, and mesh_kind. Arguments "
         "after\n"
      << "JSON override values loaded from the file. No JSON file is searched\n"
      << "for automatically.\n\n";
  printMeshKindOptions2D();
}

inline void printUsage3D(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " JSON [order] [n_lvls] [mesh_kind] [output_path]\n"
      << "   or: " << prog << " order n_lvls mesh_kind [output_path]\n\n"
      << "  JSON        Path to a JSON parameter file.\n"
      << "  order       Polynomial order >= 1\n"
      << "  n_lvls      Number of refinement levels\n"
      << "  mesh_kind   Mesh type\n"
      << "  output_path Output directory (default: output/laplacian)\n\n"
      << "CLI-only mode requires order, n_lvls, and mesh_kind. Arguments "
         "after\n"
      << "JSON override values loaded from the file. No JSON file is searched\n"
      << "for automatically.\n\n";
  printMeshKindOptions3D();
}

inline void printUsageMpi(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " JSON [order] [mesh_kind] [nel] [dof_distrib_type] [mesh_file] "
         "[output_path]\n"
      << "   or: " << prog
      << " order mesh_kind nel dof_distrib_type [mesh_file] [output_path]\n\n"
      << "  JSON             Path to a JSON parameter file.\n"
      << "  order            Polynomial order >= 1\n"
      << "  mesh_kind        Mesh type (dimension-specific, see below)\n"
      << "  nel              Mesh size/selector; meaning depends on "
         "mesh_kind\n"
      << "  dof_distrib_type DOF distribution: 0=standard, 2=MPI "
         "subdomain-wise\n"
      << "  mesh_file        Path to a mesh file, only used when "
         "mesh_kind=load_file (default: none)\n"
      << "  output_path      Output directory (default: output/laplacian)\n\n"
      << "CLI-only mode requires order, mesh_kind, nel, and dof_distrib_type.\n"
      << "Arguments after JSON override values loaded from the file. No JSON\n"
      << "file is searched for automatically.\n";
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

inline LapConfigResolved resolveLapConfig(const LapConfig& cfg) {
  if (!cfg.order.has_value()) {
    throw std::runtime_error("Missing parameter: order");
  }
  if (!cfg.n_lvls.has_value()) {
    throw std::runtime_error("Missing parameter: n_lvls");
  }
  if (!cfg.mesh_kind.has_value()) {
    throw std::runtime_error("Missing parameter: mesh_kind");
  }

  return LapConfigResolved{
      *cfg.order, *cfg.n_lvls, *cfg.mesh_kind, cfg.output_path};
}

// Load LapConfig from an explicit JSON path or from CLI values.
// CLI order: order  n_lvls  mesh_kind  [output_path]
inline LapConfigResolved parseLapParameters(int argc, char* argv[]) {
  if (argc <= 1) {
    detail::fail(
        "no parameters provided; pass a JSON path or every required CLI "
        "parameter.");
  }

  LapConfig cfg;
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
    return resolveLapConfig(cfg);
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
  return resolveLapConfig(cfg);
}

inline LapMpiConfigResolved resolveMpiLapConfig(const LapMpiConfig& cfg) {
  if (!cfg.order.has_value()) {
    throw std::runtime_error("Missing parameter: order");
  }
  if (!cfg.mesh_kind.has_value()) {
    throw std::runtime_error("Missing parameter: mesh_kind");
  }
  if (!cfg.nel.has_value()) {
    throw std::runtime_error("Missing parameter: nel");
  }
  if (!cfg.dof_distrib_type.has_value()) {
    throw std::runtime_error("Missing parameter: dof_distrib_type");
  }

  return LapMpiConfigResolved{*cfg.order,    *cfg.mesh_kind,
                              *cfg.nel,      *cfg.dof_distrib_type,
                              cfg.mesh_file, cfg.output_path};
}

// Load LapMpiConfig from an explicit JSON path or from CLI values.
// CLI order: order  mesh_kind  nel  dof_distrib_type  [mesh_file]
// [output_path]
inline LapMpiConfigResolved parseMpiLapParameters(int argc, char* argv[]) {
  if (argc <= 1) {
    detail::fail(
        "no parameters provided; pass a JSON path or every required CLI "
        "parameter.");
  }

  LapMpiConfig cfg;
  if (!detail::endsWithJson(argv[1])) {
    if (argc < 5 || argc > 7) {
      detail::fail(
          "CLI mode requires: order mesh_kind nel dof_distrib_type "
          "[mesh_file] [output_path].");
    }
    cfg.order = std::atoi(argv[1]);
    cfg.mesh_kind = argv[2];
    cfg.nel = std::atoi(argv[3]);
    cfg.dof_distrib_type = std::atoi(argv[4]);
    if (argc > 5) {
      cfg.mesh_file = argv[5];
    }
    if (argc > 6) {
      cfg.output_path = argv[6];
    }
    return resolveMpiLapConfig(cfg);
  }

  if (argc > 8) {
    detail::fail("too many arguments after the JSON path.");
  }

  const std::string json_path = argv[1];
  const auto json = detail::loadJson(json_path);
  if (json.contains("order")) {
    cfg.order = json["order"].get<int>();
  }
  if (json.contains("mesh_kind")) {
    cfg.mesh_kind = json["mesh_kind"].get<std::string>();
  }
  if (json.contains("nel")) {
    cfg.nel = json["nel"].get<int>();
  }
  if (json.contains("dof_distrib_type")) {
    cfg.dof_distrib_type = json["dof_distrib_type"].get<int>();
  }
  if (json.contains("mesh_file")) {
    cfg.mesh_file = json["mesh_file"].get<std::string>();
  }
  if (json.contains("output_path")) {
    cfg.output_path = json["output_path"].get<std::string>();
  }

  if (argc > 2) {
    cfg.order = std::atoi(argv[2]);
  }
  if (argc > 3) {
    cfg.mesh_kind = argv[3];
  }
  if (argc > 4) {
    cfg.nel = std::atoi(argv[4]);
  }
  if (argc > 5) {
    cfg.dof_distrib_type = std::atoi(argv[5]);
  }
  if (argc > 6) {
    cfg.mesh_file = argv[6];
  }
  if (argc > 7) {
    cfg.output_path = argv[7];
  }

  std::cout << "Parameters loaded from: " << json_path << "\n";
  return resolveMpiLapConfig(cfg);
}

}  // namespace lap_example

#endif
