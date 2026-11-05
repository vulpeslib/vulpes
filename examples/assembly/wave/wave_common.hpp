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
// Author: Samuele Vincenzo Angelone <samuele.vincenzo.angelone@mail.polimi.it>

// Author: Pedro Peixoto <ppeixoto@usp.br>

// Shared configuration utilities for wave equation DG examples.
// Provides parameter structs and JSON+CLI parsers for 2D and 3D runs.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_COMMON_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_COMMON_HPP_

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "vulpes/utils/env.hpp"

namespace wave_example {

struct WaveConfig {
  unsigned test_number = 2;
  int order = 2;
  int n_lvls = 3;
  std::string mesh_kind = "tria";
  std::string output_path = "output/wave";
  double time_step = 1e-4;
  double cfl_number = 0.5;
  double final_time = 1e-2;
  bool export_vtk = true;
  bool export_intermediate_steps = false;
  bool only_final = false;
  bool use_cfl = false;
};

inline void printMeshKindOptions2D() {
  std::cout
      << "Available 2D mesh kinds:\n"
      << "  circle   : non-periodic circular meshes\n"
      << "  tria     : structured triangular (Cartesian split)\n"
      << "  quad     : structured quadrilateral (Cartesian)\n"
      << "  poly     : polygonal meshes from test/data/mesh/Mesh_P_*.vtk\n"
      << "  periodic_x : structured triangular mesh periodic in x\n"
      << "  periodic_y : structured triangular mesh periodic in y\n"
      << "  periodic_xy: structured triangular mesh periodic in x and y\n"
      << "  periodic : periodic Voronoi meshes from test/data/mesh/\n"
      << "  default  : use the mesh kind defined by the test case\n"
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
  std::cout << "Usage: " << prog << " [JSON] [order] [n_lvls] [mesh_kind]\n\n"
            << "  JSON      Path to JSON parameter file (optional).\n"
            << "            Default file tried: wave_2d_parameters.json\n"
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
            << "            Default file tried: wave_3d_parameters.json\n"
            << "  order     Polynomial order >= 1 (default: 2)\n"
            << "  n_lvls    Number of refinement levels (default: 3)\n"
            << "  mesh_kind Mesh type (default: tet)\n\n"
            << "Arguments are applied in order: JSON overrides defaults,\n"
            << "then positional CLI arguments override JSON values.\n\n";
  printMeshKindOptions3D();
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

inline std::string resolveJsonPath(const std::string& json_path) {
  if (json_path.empty()) {
    return json_path;
  }

  const std::filesystem::path input_path(json_path);
  if (input_path.is_absolute()) {
    return input_path.string();
  }

  const std::filesystem::path cwd_candidate =
      std::filesystem::current_path() / input_path;
  if (std::ifstream(cwd_candidate)) {
    return cwd_candidate.string();
  }

  const std::filesystem::path repo_root = vulpes::getVulpesRoot();
  const std::filesystem::path repo_candidate = repo_root / input_path;
  if (std::ifstream(repo_candidate)) {
    return repo_candidate.string();
  }

  if (!input_path.has_parent_path()) {
    const std::filesystem::path example_candidate =
        repo_root / "examples/assembly/wave" / input_path.filename();
    if (std::ifstream(example_candidate)) {
      return example_candidate.string();
    }
  }

  return json_path;
}
}  // namespace detail

// Load WaveConfig from a JSON file, then apply positional CLI overrides.
// Positional order (after optional JSON path): order  n_lvls  mesh_kind
// Pass a non-default cfg to supply dimension-specific compiled-in defaults.
inline WaveConfig parseWaveParameters(
    int argc,
    char* argv[],
    const std::string& default_json,
    WaveConfig cfg = WaveConfig{}) {
  std::string json_path = default_json;
  int cli_start = 1;
  if (argc > 1 && detail::endsWithJson(argv[1])) {
    json_path = argv[1];
    cli_start = 2;
  }

  json_path = detail::resolveJsonPath(json_path);

  std::ifstream f(json_path);
  if (f) {
    const auto j = nlohmann::json::parse(f);
    if (j.contains("test_number")) {
      cfg.test_number = j["test_number"].get<unsigned>();
    }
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
    if (j.contains("time_step")) {
      cfg.time_step = j["time_step"].get<double>();
    }
    if (j.contains("final_time")) {
      cfg.final_time = j["final_time"].get<double>();
    }
    if (j.contains("cfl_number")) {
      cfg.cfl_number = j["cfl_number"].get<double>();
    }
    if (j.contains("export_vtk")) {
      cfg.export_vtk = j["export_vtk"].get<bool>();
    }
    if (j.contains("export_intermediate_steps")) {
      cfg.export_intermediate_steps =
          j["export_intermediate_steps"].get<bool>();
    }
    if (j.contains("only_final")) {
      cfg.only_final = j["only_final"].get<bool>();
    }
    if (j.contains("use_cfl")) {
      cfg.use_cfl = j["use_cfl"].get<bool>();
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

}  // namespace wave_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_COMMON_HPP_
