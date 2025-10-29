// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

// Routine to test the periodic mesh reading and processing

#include <fstream>
#include <map>
#include <string>

#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/utils/vmath.hpp>

template <typename FloatType, typename IndexType>
void printMeshInfo(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& mesh_name);

int main() {
  //-----------------
  // Options
  //-------------
  using namespace vulpes::geometry;
  std::map<std::string, Mesh2D<double, int32_t>> meshes;

  //-------------------------------
  // Mesh loading
  //----------------------------

  // This mesh should be "open" (i.e., have periodic ghosts)
  const std::string mesh_name =
      "/workspaces/vulpes/examples/data/periodic_mesh_voronoi.vtu";
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(mesh_name);

  printMeshInfo(mesh, "MESH READ FROM VTU");

  // Closed mesh - eliminate ghosts and close the topology
  Mesh2D<double, int32_t> mesh_closed = mesh2d::closePeriodicTopology(mesh);

  printMeshInfo(mesh_closed, "MESH CLOSED");

  // Re-open closed mesh - bringing the ghosts back
  Mesh2D<double, int32_t> mesh_reopened = mesh2d::openPeriodicTopology(mesh_closed);

  printMeshInfo(mesh_reopened, "MESH REOPENED");
  
  // Check if re-opened mesh is identical to the original one
  bool identical = (mesh.getVertexes() == mesh_reopened.getVertexes()) &&
                   (mesh.getCellToVtxMap() == mesh_reopened.getCellToVtxMap()) &&
                   (mesh.getMeshTags().tags == mesh_reopened.getMeshTags().tags);
  if (identical) {
      std::cout << "Re-opened mesh is identical to the original mesh.\n";
  } else {
      std::cout << "Re-opened mesh differs from the original mesh.\n";
  }
  
  return 0;
}

template <typename FloatType, typename IndexType>
void printMeshInfo(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& mesh_name) {
  using namespace vulpes::geometry;
  const auto& metadata = mesh.getMetadata();

  //-------------------------------
  // Print mesh information
  //----------------------------
  std::cout << "========================================\n";
  std::cout << "Mesh Information from: " << mesh_name << "\n";
  std::cout << "========================================\n\n";

  // Access double metadata
  if (!metadata.doubles.empty()) {
    std::cout << "\n========================================\n";
    std::cout << " Metadata from Field Data in Mesh:\n";

    std::cout << "\nDouble Metadata:\n";
    for (const auto& [name, values] : metadata.doubles) {
      std::cout << "  \"" << name << "\": [";
      for (size_t i = 0; i < values.size(); ++i) {
        std::cout << values[i];
        if (i < values.size() - 1) {
          std::cout << ", ";
        }
      }
      std::cout << "]\n";
    }
  }

  // Access integer metadata
  if (!metadata.ints.empty()) {
    std::cout << "\nInteger Metadata:\n";
    for (const auto& [name, values] : metadata.ints) {
      std::cout << "  \"" << name << "\": [";
      for (size_t i = 0; i < values.size(); ++i) {
        std::cout << values[i];
        if (i < values.size() - 1) {
          std::cout << ", ";
        }
      }
      std::cout << "]\n";
    }
  }

  //---------------------------
  // Print tags read from the mesh
  //-------------------------------
  const auto& mesh_tags = mesh.getMeshTags();
  std::cout << "========================================\n";
  std::cout << "Mesh Tags:\n";
  for (size_t entity_dim = 0; entity_dim < mesh_tags.tags.size();
       ++entity_dim) {
    const auto& tags_for_dim = mesh_tags.tags[entity_dim];
    if (!tags_for_dim.empty()) {
      std::cout << "Entity Dimension " << entity_dim << ":\n";
      for (const auto& [tag_name, tag_values] : tags_for_dim) {
        std::cout << "  \"" << tag_name << "\": [";
        for (size_t i = 0; i < tag_values.size(); ++i) {
          std::cout << tag_values[i];
          if (i < tag_values.size() - 1) {
            std::cout << ", ";
          }
        }
        std::cout << "]\n";
      }
    }
  }
  std::cout << "========================================\n";

  // Get mesh data
  const auto& vertices = mesh.getVertexes();
  const auto& cell_to_vtx = mesh.getCellToVtxMap();
  const auto& facet_to_vtx = mesh.getFacetToVtxMap();
  const auto& facet_to_cell = mesh.getFacetToCellMap();

  // Basic counts
  std::cout << "--- Basic Mesh Statistics ---\n";
  std::cout << "Number of vertices: " << vertices.size() << "\n";
  std::cout << "Number of cells (elements): " << cell_to_vtx.size() << "\n";
  std::cout << "Number of facets (edges): " << facet_to_vtx.size() << "\n";

  // Check if it is periodic
  std::cout << "Is the mesh periodic? ";
  bool is_periodic = mesh2d::isPeriodic(mesh);
  std::cout << (is_periodic ? "Yes" : "No") << "\n";

  // Count boundary facets
  size_t n_boundary_facets = 0;
  for (size_t i = 0; i < facet_to_cell.size(); ++i) {
    const auto& cells = facet_to_cell[i];
    if (cells.size() == 1) {
      ++n_boundary_facets;
    }
  }
  std::cout << "Number of boundary facets: " << n_boundary_facets << "\n\n";

  // Vertex coordinates
  std::cout << "--- Vertex Coordinates ---\n";
  for (size_t i = 0; i < vertices.size(); ++i) {
    std::cout << "Vertex " << i << ": (" << vertices[i][0] << ", "
              << vertices[i][1] << ")\n";
  }
  std::cout << "\n";

  // Cell connectivity
  std::cout << "--- Cell Connectivity (Cell -> Vertices) ---\n";
  for (int32_t i = 0; i < static_cast<int32_t>(cell_to_vtx.size()); ++i) {
    const auto& vtx_ids = cell_to_vtx[i];
    std::cout << "Cell " << i << ": vertices = [";
    for (int32_t j = 0; j < static_cast<int32_t>(vtx_ids.size()); ++j) {
      std::cout << vtx_ids[j];
      if (j < static_cast<int32_t>(vtx_ids.size()) - 1) {
        std::cout << ", ";
      }
    }
    std::cout << "]\n";
  }
  std::cout << "\n";

  // Facet information
  std::cout << "--- Facet Information (Facet -> Vertices, Cells) ---\n";
  for (int32_t i = 0; i < static_cast<int32_t>(facet_to_vtx.size()); ++i) {
    const auto& vtx_ids = facet_to_vtx[i];
    const auto& cell_ids = facet_to_cell[i];

    std::cout << "Facet " << i << ": vertices = [" << vtx_ids[0] << ", "
              << vtx_ids[1] << "]";

    std::cout << ", cells = [";
    for (size_t j = 0; j < cell_ids.size(); ++j) {
      std::cout << cell_ids[j];
      if (j < cell_ids.size() - 1) {
        std::cout << ", ";
      }
    }
    std::cout << "]";

    if (cell_ids.size() == 1) {
      std::cout << " (boundary)";
    }
    std::cout << "\n";
  }
  std::cout << "\n";

  // Cell centroids and metrics
  std::cout << "--- Cell Centroids and Metrics ---\n";
  for (int32_t i = 0; i < static_cast<int32_t>(cell_to_vtx.size()); ++i) {
    const auto& vtx_ids = cell_to_vtx[i];

    // Calculate centroid
    Point<double, 2> centroid(0.0, 0.0);
    for (const auto& vtx_idx : vtx_ids) {
      centroid += vertices[vtx_idx];
    }
    centroid /= static_cast<double>(vtx_ids.size());

    // Calculate area (for polygon using shoelace formula)
    double area = 0.0;
    for (int32_t j = 0; j < static_cast<int32_t>(vtx_ids.size()); ++j) {
      const auto& v1 = vertices[vtx_ids[j]];
      const auto& v2 = vertices[vtx_ids[(j + 1) % vtx_ids.size()]];
      area += v1[0] * v2[1] - v2[0] * v1[1];
    }
    area = std::abs(area) / 2.0;

    std::cout << "Cell " << i << ": centroid = (" << centroid[0] << ", "
              << centroid[1] << ")"
              << ", area = " << area << ", n_vertices = " << vtx_ids.size()
              << "\n";
  }
  std::cout << "\n";

  // Mesh quality metrics
  std::cout << "--- Mesh Quality Metrics ---\n";
  double min_area = std::numeric_limits<double>::max();
  double max_area = 0.0;
  double total_area = 0.0;

  for (int32_t i = 0; i < static_cast<int32_t>(cell_to_vtx.size()); ++i) {
    const auto& vtx_ids = cell_to_vtx[i];
    double area = 0.0;
    for (int32_t j = 0; j < static_cast<int32_t>(vtx_ids.size()); ++j) {
      const auto& v1 = vertices[vtx_ids[j]];
      const auto& v2 = vertices[vtx_ids[(j + 1) % vtx_ids.size()]];
      area += v1[0] * v2[1] - v2[0] * v1[1];
    }
    area = std::abs(area) / 2.0;

    min_area = std::min(min_area, area);
    max_area = std::max(max_area, area);
    total_area += area;
  }

  std::cout << "Minimum cell area: " << min_area << "\n";
  std::cout << "Maximum cell area: " << max_area << "\n";
  std::cout << "Average cell area: " << total_area / cell_to_vtx.size() << "\n";
  std::cout << "Total mesh area: " << total_area << "\n";
  std::cout << "Area ratio (max/min): " << max_area / min_area << "\n\n";

  std::cout << "========================================\n\n";
}
