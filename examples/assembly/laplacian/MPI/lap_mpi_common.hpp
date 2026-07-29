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

// Shared configuration utilities for the MPI Laplacian DG examples.
// Self-contained: does not depend on examples/assembly/laplacian/
// lap_common.hpp (which is sequential-only) or any other file outside this
// directory, beyond normal Vulpes library headers.
//
// The MPI examples are single-run solves (one mesh per run), not
// convergence studies: the coarsest mesh in a convergence hierarchy caps
// the usable MPI rank count, and building agglomerated hierarchies is too
// expensive to do routinely under MPI. See README.md for details and
// known limitations.

#ifndef VULPES_EXAMPLES_LAPLACIAN_MPI_LAP_MPI_COMMON_HPP_
#define VULPES_EXAMPLES_LAPLACIAN_MPI_LAP_MPI_COMMON_HPP_

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "vulpes/utils/mpi_wrappers.hpp"

namespace lap_mpi_example {

[[noreturn]] inline void abortMpi() {
  MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
  std::abort();
}

// Config for the single-run 2D MPI Laplacian example.
struct Lap2DMpiConfig {
  int order = 2;
  int nel = 8;
  int dof_distrib_type = 2;
  std::string mesh_kind = "tria";
  std::string mesh_file = "";
  std::string output_path = "output/laplacian";
};

// Config for the single-run 3D MPI Laplacian example.
struct Lap3DMpiConfig {
  int order = 2;
  int nel = 4;
  int dof_distrib_type = 2;
  std::string mesh_kind = "tet";
  std::string mesh_file = "";
  std::string output_path = "output/laplacian/";
};

inline void printMeshKindOptions2DMpi() {
  std::cout
      << "Available 2D MPI mesh kinds:\n"
      << "  tria          : structured cartesian triangular elements, "
         "nel x nel cells\n"
      << "  sqr           : structured cartesian square elements, nel x "
         "nel cells\n"
      << "  poly_meshes   : single polygonal mesh, test/data/mesh/"
         "Mesh_P_<nel>.vtk\n"
      << "                  (nel selects the file: one of 8, 16, 20, 32, "
         "64, 128, 256, 512, 1024, 2048)\n"
      << "  kway_kmeans   : k-means direct k-way agglomeration, target "
         "nel*nel groups\n"
      << "  bisect_kmeans : k-means bisection agglomeration, nel bisection "
         "levels\n"
      << "  bisect_gnn    : GNN-based bisection agglomeration, nel "
         "bisection levels\n"
      << "  load_file     : read mesh_file directly (.vtk or .vtu); nel is "
         "ignored\n\n"
      << "  NOT yet supported: 'kway_metis', 'bisect_metis' (ParMETIS "
         "agglomeration)\n"
      << "  and periodic mesh kinds. See README.md for why.\n"
      << std::endl;
}

inline void printMeshKindOptions3DMpi() {
  std::cout
      << "Available 3D MPI mesh kinds:\n"
      << "  tet       : structured cartesian tetrahedral elements, nel x "
         "nel x nel cells\n"
      << "  hexa      : structured cartesian hexahedral elements, nel x "
         "nel x nel cells\n"
      << "  cart      : alias for 'hexa'\n"
      << "  poly      : pre-tetrahedralized mesh, test/data/mesh/"
         "mesh_tet_<nel>p.vtu\n"
      << "              (nel selects the file: one of 48, 384, 1296, "
         "3072)\n"
      << "  load_file : read mesh_file directly (a full 3D .vtu mesh); nel "
         "is ignored\n\n"
      << "  NOT yet supported: ParMETIS agglomerated meshes. See "
         "README.md for why.\n"
      << std::endl;
}

inline void printUsage2DMpi(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " [JSON] [order] [mesh_kind] [nel] [dof_distrib_type] "
         "[mesh_file]\n\n"
      << "  JSON             Path to JSON parameter file (optional).\n"
      << "                   Default file tried: lap_2d_mpi_parameters.json\n"
      << "  order            Polynomial order >= 1 (default: 2)\n"
      << "  mesh_kind        Mesh type (default: tria)\n"
      << "  nel              Mesh size/selector, meaning depends on "
         "mesh_kind (default: 8)\n"
      << "  dof_distrib_type DOF distribution: 0=default, 2=MPI "
         "subdomain-wise (default: 2)\n"
      << "  mesh_file        Path to a mesh file, only used when "
         "mesh_kind=load_file\n\n"
      << "This is a single-run example: it solves on exactly one mesh, it "
         "is not a convergence study.\n\n"
      << "Arguments are applied in order: JSON overrides defaults,\n"
      << "then positional CLI arguments override JSON values.\n\n";
  printMeshKindOptions2DMpi();
}

inline void printUsage3DMpi(const char* prog) {
  std::cout
      << "Usage: " << prog
      << " [JSON] [order] [mesh_kind] [nel] [dof_distrib_type] "
         "[mesh_file]\n\n"
      << "  JSON             Path to JSON parameter file (optional).\n"
      << "                   Default file tried: lap_3d_mpi_parameters.json\n"
      << "  order            Polynomial order >= 1 (default: 2)\n"
      << "  mesh_kind        Mesh type (default: tet)\n"
      << "  nel              Mesh size/selector, meaning depends on "
         "mesh_kind (default: 4)\n"
      << "  dof_distrib_type DOF distribution: 0=default, 2=MPI "
         "subdomain-wise (default: 2)\n"
      << "  mesh_file        Path to a mesh file, only used when "
         "mesh_kind=load_file\n\n"
      << "This is a single-run example: it solves on exactly one mesh, it "
         "is not a convergence study.\n\n"
      << "Arguments are applied in order: JSON overrides defaults,\n"
      << "then positional CLI arguments override JSON values.\n\n";
  printMeshKindOptions3DMpi();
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

// Load Lap2DMpiConfig from a JSON file, then apply positional CLI overrides.
// Positional order: order  mesh_kind  nel  dof_distrib_type  mesh_file
inline Lap2DMpiConfig parseLap2DMpiParameters(
    int argc, char* argv[], const std::string& default_json) {
  Lap2DMpiConfig cfg;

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
    if (j.contains("mesh_file")) {
      cfg.mesh_file = j["mesh_file"].get<std::string>();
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
  if (argc > cli_start + 4) {
    cfg.mesh_file = argv[cli_start + 4];
  }

  return cfg;
}

// Load Lap3DMpiConfig from a JSON file, then apply positional CLI overrides.
// Positional order: order  mesh_kind  nel  dof_distrib_type  mesh_file
inline Lap3DMpiConfig parseLap3DMpiParameters(
    int argc, char* argv[], const std::string& default_json) {
  Lap3DMpiConfig cfg;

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
    if (j.contains("mesh_file")) {
      cfg.mesh_file = j["mesh_file"].get<std::string>();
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
  if (argc > cli_start + 4) {
    cfg.mesh_file = argv[cli_start + 4];
  }

  return cfg;
}

}  // namespace lap_mpi_example

#endif  // VULPES_EXAMPLES_LAPLACIAN_MPI_LAP_MPI_COMMON_HPP_
