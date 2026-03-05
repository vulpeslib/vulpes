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

#include <filesystem>
#include <fstream>
#include <iomanip>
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
    const std::string& label,
    size_t max_cells_to_print = 5);

template <typename FloatType, typename IndexType>
void printMeshInfo(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& mesh_name,
    size_t max_debug_items = 10);

template <typename FloatType, typename IndexType>
bool compareMeshes(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh1,
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh2,
    bool check_vertices = true,
    const std::string& header = "");

template <typename FloatType, typename IndexType>
std::vector<FloatType> calculateBarycenterNorms(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh);

int main() {
  //-----------------
  // Options
  //-------------
  using namespace vulpes::geometry;
  std::map<std::string, Mesh2D<double, int32_t>> meshes;

  // Data directory path
  const std::string data_dir = "/workspaces/vulpes/test/data/mesh/";

  // Maximum number of items to print in debug output (vertices, cells, facets)
  const size_t max_debug_items = 10;

  // Output directory for exports
  const std::string output_dir = "/workspaces/vulpes/build/output_vtk/";
  std::filesystem::create_directories(output_dir);

  //-------------------------------
  // Mesh loading
  //----------------------------
  std::cout << "\n========================================\n";
  std::cout << "Loading periodic mesh \n";
  std::cout << "========================================\n";

  // This mesh should be "open" (i.e., have periodic ghosts)
  // Periodic meshes can be generated using:
  // https://github.com/favba/VoronoiMeshes.jl
  const std::string mesh_name = data_dir + "periodic_mesh_voronoi.vtu";
  // const std::string mesh_name = data_dir + "mesh_periodic_p3_voronoi.vtu";
  // const std::string mesh_name =
  // "/workspaces/vulpes/examples/data/mesh_periodic_almost_squared.vtu";
  Mesh2D<double, int32_t> mesh = mesh2d::read<double, int32_t>(mesh_name);
  // Alert: when reading the mesh, Vulpes will automatically close the
  // topology!! Closed mesh - eliminate ghosts and close the topology
  // Mesh2D<double, int32_t> mesh_closed = mesh2d::closePeriodicTopology(mesh);

  printMeshInfo(mesh, "MESH READ FROM VTU (AUTOCLOSED)", max_debug_items);
  testCellGeometry(mesh, "MESH READ FROM VTU (AUTOCLOSED)");

  // Re-open closed mesh - bringing the ghosts back
  Mesh2D<double, int32_t> mesh_reopened = mesh2d::openPeriodicTopology(mesh);

  printMeshInfo(
      mesh_reopened, "MESH REOPENED  (ghosts restored)", max_debug_items);
  testCellGeometry(
      mesh_reopened, "MESH REOPENED (ghosts restored)", max_debug_items / 2);

  // Test the mesh exporter -----------------------------
  std::cout << "\n========================================\n";
  std::cout << "Exporting meshes for comparison\n";
  std::cout << "========================================\n";

  // Export original mesh loaded
  // Since it was automatically closed, it will re-open for to export
  std::string exported_original_mesh_file =
      output_dir + "periodic_mesh_original_export.vtu";
  vulpes::geometry::MeshExporter<vulpes::geometry::Mesh2D<double, int32_t>>
      mesh_exported(mesh);
  mesh_exported.save(exported_original_mesh_file);
  std::cout << "Exported original mesh to: " << exported_original_mesh_file
            << "\n";

  // Export reopened mesh with double precision - test precision option
  std::string exported_reopened_mesh_double_file =
      output_dir + "periodic_mesh_reopened_double_export.vtu";
  vulpes::geometry::VtuOptions options_double;
  options_double.coordinate_precision =
      vulpes::geometry::CoordinatePrecision::Float64;
  vulpes::geometry::MeshExporter<vulpes::geometry::Mesh2D<double, int32_t>>
      mesh_exported_reopened(mesh_reopened, options_double);
  mesh_exported_reopened.save(exported_reopened_mesh_double_file);
  std::cout << "Exported reopened mesh (double precision) to: "
            << exported_reopened_mesh_double_file << "\n";

  std::cout << "========================================\n\n";

  //-------------------------------
  // Mesh loading from export - re-testing everything
  //----------------------------

  // Read an exported "open" mesh (i.e., have periodic ghosts)
  // Vulpes will automatically close the topology upon reading

  Mesh2D<double, int32_t> mesh_loaded_from_export =
      mesh2d::read<double, int32_t>(exported_original_mesh_file);
  // Closed mesh - eliminate ghosts and close the topology
  // Mesh2D<double, int32_t> mesh_closed_from_export =
  //    mesh2d::closePeriodicTopology(mesh_loaded_from_export);

  printMeshInfo(
      mesh_loaded_from_export, "MESH READ FROM EXPORTED VTU (AUTOCLOSED)");
  testCellGeometry(
      mesh_loaded_from_export, "MESH READ FROM EXPORTED VTU (AUTOCLOSED)");

  // Re-open closed mesh - bringing the ghosts back
  Mesh2D<double, int32_t> mesh_reopened_from_export =
      mesh2d::openPeriodicTopology(mesh_loaded_from_export);

  printMeshInfo(
      mesh_reopened_from_export, "REOPENED MESH FOR EXPORT (ghosts restored)");
  testCellGeometry(
      mesh_reopened_from_export, "REOPENED MESH FOR EXPORT (ghosts restored)");

  // Check if meshes match as they should
  compareMeshes(
      mesh, mesh_loaded_from_export, true,
      "Comparing auto-closed exported mesh with original auto-closed mesh");

  compareMeshes(
      mesh_reopened, mesh_reopened_from_export, true,
      "Comparing manually opened mesh with manually opened exported and loaded "
      "mesh");

  // Test submesh export with barycenter norms
  std::cout << "\n========================================\n";
  std::cout << "Exporting submesh with barycenter norms\n";
  std::cout << "========================================\n";

  // Calculate barycenter norms for each cell
  auto barycenter_norms = calculateBarycenterNorms(mesh);

  // Create submesh exporter with minimum 10 triangles per cell
  std::string submesh_export_file =
      output_dir + "periodic_mesh_submesh_barycenter_export.vtu";
  vulpes::geometry::MeshExporterSubmesh<
      vulpes::geometry::Mesh2D<double, int32_t>>
      submesh_exporter(mesh, 10);

  // Attach barycenter norms as cell data
  submesh_exporter.attachCellData("barycenter_norm", barycenter_norms);

  // Save
  submesh_exporter.save(submesh_export_file);
  std::cout << "Exported submesh with barycenter norms to: "
            << submesh_export_file << "\n";
  std::cout << "========================================\n\n";

  return 0;
}

// Test function to verify Cell2D construction with periodic ghost vertices
template <typename FloatType, typename IndexType>
void testCellGeometry(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh,
    const std::string& label,
    size_t max_cells_to_print) {
  using namespace vulpes::geometry;

  std::cout << "\n========================================\n";
  std::cout << "Cell Geometry Test: " << label << "\n";
  std::cout << "========================================\n";

  const IndexType num_cells = mesh.getCellToVtxMap().size();
  std::cout << "Number of cells: " << num_cells << "\n\n";

  // Test first few cells and print detailed info
  const IndexType num_to_print =
      std::min(static_cast<IndexType>(max_cells_to_print), num_cells);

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
    const std::string& mesh_name,
    size_t max_debug_items) {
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

  // Vertex coordinates (limited)
  std::cout << "--- Vertex Coordinates (max " << max_debug_items << ") ---\n";
  const size_t n_vtx_print =
      std::min(max_debug_items, static_cast<size_t>(vertices.size()));
  for (size_t i = 0; i < n_vtx_print; ++i) {
    std::cout << "Vertex " << i << ": (" << vertices[i][0] << ", "
              << vertices[i][1] << ")\n";
  }
  if (vertices.size() > max_debug_items) {
    std::cout << "... and " << (vertices.size() - max_debug_items)
              << " more vertices\n";
  }
  std::cout << "\n";

  // Cell connectivity (limited)
  std::cout << "--- Cell Connectivity (max " << max_debug_items
            << " cells) ---\n";
  const size_t n_cells_print =
      std::min(max_debug_items, static_cast<size_t>(cell_to_vtx.size()));
  for (size_t i = 0; i < n_cells_print; ++i) {
    const auto& vtx_ids = cell_to_vtx[i];
    std::cout << "Cell " << i << ": vertices = [";
    for (size_t j = 0; j < static_cast<size_t>(vtx_ids.size()); ++j) {
      std::cout << vtx_ids[j];
      if (j < static_cast<size_t>(vtx_ids.size()) - 1) {
        std::cout << ", ";
      }
    }
    std::cout << "]\n";
  }
  if (static_cast<size_t>(cell_to_vtx.size()) > max_debug_items) {
    std::cout << "... and "
              << (static_cast<size_t>(cell_to_vtx.size()) - max_debug_items)
              << " more cells\n";
  }
  std::cout << "\n";

  // Facet information (limited)
  std::cout << "--- Facet Information (max " << max_debug_items
            << " facets) ---\n";
  const size_t n_facets_print =
      std::min(max_debug_items, static_cast<size_t>(facet_to_vtx.size()));
  for (size_t i = 0; i < n_facets_print; ++i) {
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
  if (static_cast<size_t>(facet_to_vtx.size()) > max_debug_items) {
    std::cout << "... and "
              << (static_cast<size_t>(facet_to_vtx.size()) - max_debug_items)
              << " more facets\n";
  }
  std::cout << "\n";

  std::cout << "========================================\n\n";
}

template <typename FloatType, typename IndexType>
bool compareMeshes(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh1,
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh2,
    bool check_vertices,
    const std::string& header) {
  // Print header if provided
  if (!header.empty()) {
    std::cout << "\n========================================\n";
    std::cout << header << "\n";
    std::cout << "========================================\n";
  }

  // Check vertices if requested
  if (check_vertices) {
    const auto& vtx1 = mesh1.getVertexes();
    const auto& vtx2 = mesh2.getVertexes();

    bool vertices_differ = false;
    if (vtx1.size() != vtx2.size()) {
      vertices_differ = true;
    } else {
      // Use epsilon for floating point comparison (ignore differences < 1e-5)
      const FloatType epsilon = 1e-5;
      for (size_t i = 0; i < vtx1.size(); ++i) {
        if (std::abs(vtx1[i][0] - vtx2[i][0]) > epsilon ||
            std::abs(vtx1[i][1] - vtx2[i][1]) > epsilon) {
          vertices_differ = true;
          break;
        }
      }
    }

    if (vertices_differ) {
      std::cout << "  [DIFFERENCE] Vertices differ\n";
      const FloatType epsilon = 1e-5;
      std::cout << "\n  Vertex Comparison (Mesh1 vs Mesh2):\n";
      std::cout << "  Index       Mesh1 (x, y)              Mesh2 (x, y)       "
                   "        Delta\n";
      std::cout << "  " << std::string(90, '-') << "\n";
      size_t max_vtx = std::max(vtx1.size(), vtx2.size());
      for (size_t i = 0; i < max_vtx; ++i) {
        std::cout << "  " << std::setw(5) << i << "    ";
        bool differs = false;
        if (i < vtx1.size()) {
          std::cout << "(" << std::setw(12) << std::fixed
                    << std::setprecision(6) << vtx1[i][0] << ", "
                    << std::setw(12) << vtx1[i][1] << ")  ";
        } else {
          std::cout << std::string(30, ' ');
        }
        if (i < vtx2.size()) {
          std::cout << "(" << std::setw(12) << std::fixed
                    << std::setprecision(6) << vtx2[i][0] << ", "
                    << std::setw(12) << vtx2[i][1] << ")";
          if (i < vtx1.size()) {
            FloatType dx = std::abs(vtx1[i][0] - vtx2[i][0]);
            FloatType dy = std::abs(vtx1[i][1] - vtx2[i][1]);
            if (dx > epsilon || dy > epsilon) {
              differs = true;
              std::cout << "  *(" << std::scientific << std::setprecision(2)
                        << dx << ", " << dy << ")";
            }
          }
        }
        if (differs) {
          std::cout << " <-- DIFFERS";
        }
        std::cout << "\n";
      }
      std::cout << "\n";
      return false;
    }
  }

  // Check cell-to-vertex map
  if (mesh1.getCellToVtxMap() != mesh2.getCellToVtxMap()) {
    std::cout << "  [DIFFERENCE] Cell-to-vertex maps differ\n";
    return false;
  }

  // Check mesh tags
  if (mesh1.getMeshTags().tags != mesh2.getMeshTags().tags) {
    std::cout << "  [DIFFERENCE] Mesh tags differ\n";
    return false;
  }

  std::cout
      << "  [SUCCESS] Meshes are identical (except for coordinate precision)\n";
  return true;
}

// Helper function to calculate barycenter norms for each cell
template <typename FloatType, typename IndexType>
std::vector<FloatType> calculateBarycenterNorms(
    const vulpes::geometry::Mesh2D<FloatType, IndexType>& mesh) {
  using namespace vulpes::geometry;
  const IndexType num_cells = mesh.numCells();
  std::vector<FloatType> barycenter_norms(num_cells);

  for (IndexType cell_id = 0; cell_id < num_cells; ++cell_id) {
    Cell2D<FloatType, IndexType> cell(mesh, cell_id, CellInitBarycenter);
    const auto& barycenter = cell.barycenter();
    barycenter_norms[cell_id] = std::sqrt(
        barycenter[0] * barycenter[0] + barycenter[1] * barycenter[1]);
  }
  return barycenter_norms;
}
