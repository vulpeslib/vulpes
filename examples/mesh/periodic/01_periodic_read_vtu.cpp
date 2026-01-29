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

// Routine to test the periodic mesh reading, processing, exporting, and
// re-reading (loading)

#include <fstream>
#include <limits>
#include <map>
#include <string>

#include <vulpes/geometry/kmeans.hpp>
#include <vulpes/geometry/mesh.hpp>
#include <vulpes/geometry/mesh_exporter.hpp>
#include <vulpes/geometry/mesh_metrics.hpp>
#include <vulpes/utils/vmath.hpp>

// Forward declarations
template <typename FloatType, typename IndexType>
void testCellGeometry(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& label);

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

  // Data directory path
  const std::string data_dir = "/workspaces/vulpes/examples/data/";

  //-------------------------------
  // Mesh loading
  //----------------------------

  // This mesh should be "open" (i.e., have periodic ghosts)
  // Periodic meshes can be generated using:
  // https://github.com/favba/VoronoiMeshes.jl
  const std::string mesh_name = data_dir + "periodic_mesh_voronoi.vtu";
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(mesh_name);

  printMeshInfo(mesh, "MESH READ FROM VTU");
  testCellGeometry(mesh, "OPEN MESH (with ghosts)");

  // Closed mesh - eliminate ghosts and close the topology
  Mesh2D<double, int32_t> mesh_closed = mesh2d::closePeriodicTopology(mesh);

  printMeshInfo(mesh_closed, "MESH CLOSED");
  testCellGeometry(mesh_closed, "CLOSED MESH (no ghosts)");

  // Re-open closed mesh - bringing the ghosts back
  Mesh2D<double, int32_t> mesh_reopened =
      mesh2d::openPeriodicTopology(mesh_closed);

  printMeshInfo(mesh_reopened, "MESH REOPENED");
  testCellGeometry(mesh_reopened, "REOPENED MESH (ghosts restored)");

  // Check if re-opened mesh is identical to the original one
  bool identical =
      (mesh.getVertexes() == mesh_reopened.getVertexes()) &&
      (mesh.getCellToVtxMap() == mesh_reopened.getCellToVtxMap()) &&
      (mesh.getMeshTags().tags == mesh_reopened.getMeshTags().tags);
  if (identical) {
    std::cout << "Re-opened mesh is identical to the original mesh.\n";
  } else {
    std::cout << "Re-opened mesh differs from the original mesh.\n";
  }

  // Test the mesh exporter -----------------------------
  std::cout << "\n========================================\n";
  std::cout << "Exporting meshes for comparison\n";
  std::cout << "========================================\n";

  // Export original mesh
  std::string original_mesh_file =
      data_dir + "periodic_mesh_original_export.vtu";
  vulpes::geometry::MeshExporter<vulpes::geometry::Mesh2D<double, int32_t>>
      exporter_original(mesh);
  exporter_original.save(original_mesh_file);
  std::cout << "Exported original mesh to: " << original_mesh_file << "\n";

  // Export reopened mesh with double precision - test precision option
  std::string reopened_mesh_double_file =
      data_dir + "periodic_mesh_reopened_double.vtu";
  vulpes::geometry::VtuOptions options_double;
  options_double.coordinate_precision =
      vulpes::geometry::CoordinatePrecision::Float64;
  vulpes::geometry::MeshExporter<vulpes::geometry::Mesh2D<double, int32_t>>
      exporter_reopened_double(mesh_reopened, options_double);
  exporter_reopened_double.save(reopened_mesh_double_file);
  std::cout << "Exported reopened mesh (double precision) to: "
            << reopened_mesh_double_file << "\n";

  // Try to export closed mesh for reference
  std::string closed_mesh_file = data_dir + "periodic_mesh_closed_export.vtu";
  vulpes::geometry::MeshExporter<vulpes::geometry::Mesh2D<double, int32_t>>
      exporter_closed(mesh_closed);
  exporter_closed.save(closed_mesh_file);
  std::cout << "Exported attempt of closed mesh to: " << closed_mesh_file
            << "\n";

  std::cout << "========================================\n\n";

  //-------------------------------
  // Mesh loading from export - re-testing everything
  //----------------------------

  // Read an exported "open" mesh (i.e., have periodic ghosts)
  const std::string export_mesh_name =
      data_dir + "periodic_mesh_reopened_double.vtu";
  Mesh2D<double, int32_t> mesh_loaded_from_export =
      mesh2d::read<double, int32_t>(export_mesh_name);

  printMeshInfo(mesh_loaded_from_export, "MESH READ FROM EXPORTED VTU");
  testCellGeometry(mesh_loaded_from_export, "OPEN MESH (with ghosts)");

  // Closed mesh - eliminate ghosts and close the topology
  Mesh2D<double, int32_t> mesh_closed_from_export =
      mesh2d::closePeriodicTopology(mesh_loaded_from_export);

  printMeshInfo(mesh_closed_from_export, "MESH CLOSED");
  testCellGeometry(mesh_closed_from_export, "CLOSED MESH (no ghosts)");

  // Re-open closed mesh - bringing the ghosts back
  Mesh2D<double, int32_t> mesh_reopened_from_export =
      mesh2d::openPeriodicTopology(mesh_closed_from_export);

  printMeshInfo(mesh_reopened_from_export, "MESH REOPENED");
  testCellGeometry(
      mesh_reopened_from_export, "REOPENED MESH (ghosts restored)");

  // Check if re-opened mesh is identical to the original one
  bool identical_from_export =
      (mesh.getVertexes() == mesh_reopened_from_export.getVertexes()) &&
      (mesh.getCellToVtxMap() == mesh_reopened_from_export.getCellToVtxMap()) &&
      (mesh.getMeshTags().tags == mesh_reopened_from_export.getMeshTags().tags);
  if (identical_from_export) {
    std::cout << "Re-opened exported mesh is identical to the original mesh.\n";
  } else {
    std::cout << "Re-opened exported mesh differs from the original mesh.\n";
  }

  return 0;
}

// Test function to verify Cell2D construction with periodic ghost vertices
template <typename FloatType, typename IndexType>
void testCellGeometry(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& label) {
  using namespace vulpes::geometry;

  std::cout << "\n========================================\n";
  std::cout << "Cell Geometry Test: " << label << "\n";
  std::cout << "========================================\n";

  const IndexType num_cells = mesh.getCellToVtxMap().size();
  std::cout << "Number of cells: " << num_cells << "\n\n";

  // Test first few cells and print detailed info
  const IndexType num_to_print = std::min(static_cast<IndexType>(5), num_cells);

  for (IndexType cell_id = 0; cell_id < num_to_print; ++cell_id) {
    std::cout << "Cell " << cell_id << ":\n";

    // Create Cell2D object with all geometric properties
    Cell2D<FloatType, IndexType> cell(
        mesh, cell_id,
        CellInitMeasure | CellInitBarycenter | CellInitDiameter |
            CellInitNormals | CellInitBBox | CellInitFaces |
            CellInitFaceDiameter | CellInitInscribedDiameter);

    // Print vertices
    std::cout << "  Vertices (" << cell.vtxs().cols() << "):\n";
    for (Eigen::Index i = 0; i < cell.vtxs().cols(); ++i) {
      std::cout << "    v" << i << ": (" << cell.vtxs()(0, i) << ", "
                << cell.vtxs()(1, i) << ")\n";
    }

    // Print measure (area)
    std::cout << "  Measure (Area): " << cell.measure() << "\n";

    // Print barycenter
    std::cout << "  Barycenter: (" << cell.barycenter()[0] << ", "
              << cell.barycenter()[1] << ")\n";

    // Print diameter
    std::cout << "  Diameter: " << cell.diameter() << "\n";

    // Print BBox
    const auto& bbox = cell.bbox();
    std::cout << "  BBox: [(" << bbox(0, 0) << ", " << bbox(1, 0) << "), ("
              << bbox(0, 1) << ", " << bbox(1, 1) << ")]\n";

    // Print normals
    std::cout << "  Normals (" << cell.normals().cols() << " faces):\n";
    for (Eigen::Index i = 0; i < cell.normals().cols(); ++i) {
      std::cout << "    n" << i << ": (" << cell.normals()(0, i) << ", "
                << cell.normals()(1, i) << ")\n";
    }

    // Print inscribed diameter
    std::cout << "  Inscribed Diameter: " << cell.inscribedDiameter() << "\n";

    // Print face diameters
    const auto& face_diameters = cell.faceDiam();
    std::cout << "  Face Diameters (" << face_diameters.size() << " faces):\n";
    for (Eigen::Index i = 0;
         i < static_cast<Eigen::Index>(face_diameters.size()); ++i) {
      std::cout << "    face " << i << ": " << face_diameters[i] << "\n";
    }

    std::cout << "\n";
  }

  // Compute statistics over all cells
  FloatType min_area = std::numeric_limits<FloatType>::max();
  FloatType max_area = std::numeric_limits<FloatType>::min();
  FloatType total_area = 0.0;
  FloatType min_diameter = std::numeric_limits<FloatType>::max();
  FloatType max_diameter = std::numeric_limits<FloatType>::min();

  FloatType min_inscribed_diameter = std::numeric_limits<FloatType>::max();
  FloatType max_inscribed_diameter = std::numeric_limits<FloatType>::min();
  FloatType total_inscribed_diameter = 0.0;

  for (IndexType cell_id = 0; cell_id < num_cells; ++cell_id) {
    Cell2D<FloatType, IndexType> cell(
        mesh, cell_id,
        CellInitMeasure | CellInitDiameter | CellInitInscribedDiameter);

    FloatType area = cell.measure();
    FloatType diam = cell.diameter();
    FloatType inscribed_diam = cell.inscribedDiameter();

    min_area = std::min(min_area, area);
    max_area = std::max(max_area, area);
    total_area += area;
    min_diameter = std::min(min_diameter, diam);
    max_diameter = std::max(max_diameter, diam);
    min_inscribed_diameter = std::min(min_inscribed_diameter, inscribed_diam);
    max_inscribed_diameter = std::max(max_inscribed_diameter, inscribed_diam);
    total_inscribed_diameter += inscribed_diam;
  }

  std::cout << "Statistics over all cells:\n";
  std::cout << "  Total area: " << total_area << "\n";
  std::cout << "  Min area: " << min_area << "\n";
  std::cout << "  Max area: " << max_area << "\n";
  std::cout << "  Average area: " << (total_area / num_cells) << "\n";
  std::cout << "  Min diameter: " << min_diameter << "\n";
  std::cout << "  Max diameter: " << max_diameter << "\n";
  std::cout << "  Min inscribed diameter: " << min_inscribed_diameter << "\n";
  std::cout << "  Max inscribed diameter: " << max_inscribed_diameter << "\n";
  std::cout << "  Average inscribed diameter: "
            << (total_inscribed_diameter / num_cells) << "\n";
  std::cout << "========================================\n\n";
}

template <typename FloatType, typename IndexType>
void printMeshInfo(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& mesh_name) {
  using namespace vulpes::geometry;
  const auto& metadata = mesh.getMetadata();

  // Print mesh information
  std::cout << "========================================\n";
  std::cout << "Mesh Information from: " << mesh_name << "\n";
  std::cout << "========================================\n\n";

  // Access double metadata
  if (!metadata.doubles.empty()) {
    std::cout << "\n========================================\n";
    std::cout << "Metadata from Field Data in Mesh:\n";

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

  // Print tags read from the mesh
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

  std::cout << "========================================\n\n";
}
