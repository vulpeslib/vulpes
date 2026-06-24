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

// Author: Pedro Peixoto <ppeixoto@usp.br>

// Shared configuration utilities for Laplacian DG examples.
// Provides parameter structs and JSON+CLI parsers for 2D, 3D, and MPI runs.

#ifndef VULPES_EXAMPLES_LAPLACIAN_LAP_COMMON_HPP_
#define VULPES_EXAMPLES_LAPLACIAN_LAP_COMMON_HPP_

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

namespace lap_example {

// Shared config for 2D and 3D convergence runs.
struct LapConfig {
  int order = 2;
  int n_lvls = 3;
  std::string mesh_kind = "tria";
  std::string output_path = "output/laplacian";
};

// Config for the 3D MPI performance benchmark.
struct LapMpiConfig {
  int order = 1;
  std::string mesh_kind = "cart";
  int nel = 8;
  int dof_distrib_type = 0;
  std::string output_path = "output/laplacian";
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
  std::cout << "Usage: " << prog << " [JSON] [order] [n_lvls] [mesh_kind]\n\n"
            << "  JSON      Path to JSON parameter file (optional).\n"
            << "            Default file tried: lap_2d_parameters.json\n"
            << "  order     Polynomial order >= 1 (default: 2)\n"
            << "  n_lvls    Number of refinement levels (default: 3)\n"
            << "  mesh_kind Mesh type (default: tria)\n\n"
            << "Arguments are applied in order: JSON overrides defaults,\n"
            << "then positional CLI arguments override JSON values.\n\n";
  printMeshKindOptions2D();
}

inline void printUsage3D(const char* prog) {
  std::cout << "Usage: " << prog << " [JSON] [order] [n_lvls] [mesh_kind]\n\n"
            << "  JSON      Path to JSON parameter file (optional).\n"
            << "            Default file tried: lap_3d_parameters.json\n"
            << "  order     Polynomial order >= 1 (default: 2)\n"
            << "  n_lvls    Number of refinement levels (default: 3)\n"
            << "  mesh_kind Mesh type (default: tet)\n\n"
            << "Arguments are applied in order: JSON overrides defaults,\n"
            << "then positional CLI arguments override JSON values.\n\n";
  printMeshKindOptions3D();
}

inline void printUsageMpi(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " [JSON] [order] [mesh_kind] [nel] [dof_distrib_type]\n\n"
      << "  JSON             Path to JSON parameter file (optional).\n"
      << "                   Default file tried: lap_3d_mpi_parameters.json\n"
      << "  order            Polynomial order >= 1 (default: 1)\n"
      << "  mesh_kind        Mesh type: tet | hexa | cart | poly (default: "
         "cart)\n"
      << "                   hexa and cart are aliases for hexahedral mesh\n"
      << "  nel              Cells per edge (default: 8)\n"
      << "  dof_distrib_type DOF distribution: 0=default, 2=MPI subdomain-wise "
         "(default: 0)\n\n"
      << "Arguments are applied in order: JSON overrides defaults,\n"
      << "then positional CLI arguments override JSON values.\n\n";
}

namespace detail {
inline bool endsWithJson(const char* s) {
  const std::string str(s);
  return str.size() >= 5 && str.compare(str.size() - 5, 5, ".json") == 0;
}
inline bool isHelpFlag(const char* s) {
  const std::string str(s);
  return str == "-h" || str == "--help";
}
}  // namespace detail

// Load LapConfig from a JSON file, then apply positional CLI overrides.
// Positional order: order  n_lvls  mesh_kind
// If argv[1] ends in ".json", it is used as the JSON path and positional
// args shift accordingly; otherwise default_json is tried.
inline LapConfig parseLapParameters(
    int argc, char* argv[], const std::string& default_json) {
  LapConfig cfg;

  std::string json_path = default_json;
  int cli_start = 1;
  if (argc > 1 && detail::endsWithJson(argv[1])) {
    json_path = argv[1];
    cli_start = 2;
  }

  std::ifstream f(json_path);
  if (f) {
    const auto j = nlohmann::json::parse(f);
    if (j.contains("order")) {
      cfg.order = j["order"].get<int>();
    }
    if (j.contains("n_lvls")) {
      cfg.n_lvls = j["n_lvls"].get<int>();
    }
    if (j.contains("mesh_kind")) {
      cfg.mesh_kind = j["mesh_kind"].get<std::string>();
    }
    if (j.contains("output_path")) {
      cfg.output_path = j["output_path"].get<std::string>();
    }
    std::cout << "Parameters loaded from: " << json_path << "\n";
  } else {
    std::cout << "Parameters: JSON not found (" << json_path
              << "), using compiled-in defaults.\n";
  }

  if (argc > cli_start) {
    cfg.order = std::atoi(argv[cli_start]);
  }
  if (argc > cli_start + 1) {
    cfg.n_lvls = std::atoi(argv[cli_start + 1]);
  }
  if (argc > cli_start + 2) {
    cfg.mesh_kind = argv[cli_start + 2];
  }

  return cfg;
}

// Load LapMpiConfig from a JSON file, then apply positional CLI overrides.
// Positional order: order  mesh_kind  nel  dof_distrib_type
inline LapMpiConfig parseMpiLapParameters(
    int argc, char* argv[], const std::string& default_json) {
  LapMpiConfig cfg;

  std::string json_path = default_json;
  int cli_start = 1;
  if (argc > 1 && detail::endsWithJson(argv[1])) {
    json_path = argv[1];
    cli_start = 2;
  }

  std::ifstream f(json_path);
  if (f) {
    const auto j = nlohmann::json::parse(f);
    if (j.contains("order")) {
      cfg.order = j["order"].get<int>();
    }
    if (j.contains("mesh_kind")) {
      cfg.mesh_kind = j["mesh_kind"].get<std::string>();
    }
    if (j.contains("nel")) {
      cfg.nel = j["nel"].get<int>();
    }
    if (j.contains("dof_distrib_type")) {
      cfg.dof_distrib_type = j["dof_distrib_type"].get<int>();
    }
    if (j.contains("output_path")) {
      cfg.output_path = j["output_path"].get<std::string>();
    }
    std::cout << "Parameters loaded from: " << json_path << "\n";
  } else {
    std::cout << "Parameters: JSON not found (" << json_path
              << "), using compiled-in defaults.\n";
  }

  if (argc > cli_start) {
    cfg.order = std::atoi(argv[cli_start]);
  }
  if (argc > cli_start + 1) {
    cfg.mesh_kind = argv[cli_start + 1];
  }
  if (argc > cli_start + 2) {
    cfg.nel = std::atoi(argv[cli_start + 2]);
  }
  if (argc > cli_start + 3) {
    cfg.dof_distrib_type = std::atoi(argv[cli_start + 3]);
  }

  return cfg;
}

}  // namespace lap_example

#endif
