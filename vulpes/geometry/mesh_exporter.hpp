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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_GEOMETRY_MESH_EXPORTER_HPP_
#define VULPES_GEOMETRY_MESH_EXPORTER_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <vtkAppendFilter.h>
#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkFloatArray.h>
#include <vtkIdList.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataReader.h>
#include <vtkPolygon.h>
#include <vtkPolyhedron.h>
#include <vtkSmartPointer.h>
#include <vtkTetra.h>
#include <vtkTriangle.h>
#include <vtkType.h>
#include <vtkUnstructuredGrid.h>
#include <vtkUnstructuredGridWriter.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/kdtree.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/geometry/traits.hpp"
#include "vulpes/utils/serialize.hpp"

namespace vulpes {
namespace geometry {

/**
 * @brief Specifies the data mode for writing XML files.
 *
 * This enum defines different methods for storing data within a VTK XML file,
 * which affects how the data is encoded and compressed.
 */
enum DataMode : std::uint8_t {
  /**
   * @brief Data is written as plain text (ASCII).
   */
  Ascii = vtkXMLWriterBase::Ascii,
  /**
   * @brief Data is written as raw binary.
   */
  Binary = vtkXMLWriterBase::Binary,
  /**
   * @brief Data is appended in a Base64-encoded format.
   *
   * This is generally the recommended mode for efficiency.
   */
  Base64 = vtkXMLWriterBase::Appended
};

/**
 * @brief Configuration options for VTU file export.
 *
 * This struct holds settings that control how a VTK Unstructured Grid (.vtu)
 * file is written, including compression and data encoding.
 */
struct VtuOptions {
  /**
   * @brief The compression type to use for the output file.
   *
   * Defaults to ZLIB for efficient compression.
   */
  vtkXMLWriterBase::CompressorType compressor_type =
      vtkXMLWriterBase::CompressorType::ZLIB;
  /**
   * @brief The data encoding mode.
   *
   * Defaults to Base64, which is the recommended format for performance.
   */
  DataMode data_mode = DataMode::Base64;
};

/**
 * @brief Base class for exporting a mesh to VTK file formats.
 *
 * This template class provides the core functionality for converting a mesh
 * data structure into one or more VTK unstructured grids and saving them to
 * a file. It handles the common tasks of writing VTU or VTK files.
 *
 * @tparam MeshDerived The derived mesh class, which must be derived from
 * MeshBase
 */
template <typename MeshDerived>
class MeshExporterBase {
 public:
  /**
   * @brief The index type used by the mesh.
   */
  using index_t = MeshDerived::index_t;

  /**
   * @brief Constructs a `MeshExporterBase` for a given mesh.
   * @param mesh The mesh to be exported.
   */
  explicit MeshExporterBase(const MeshDerived& mesh) : m_mesh(mesh) {};

  /**
   * @brief Saves the mesh data to a file.
   *
   * This method writes the internal VTK grid data to the specified filename.
   * It supports `.vtu` (VTK Unstructured Grid XML) and `.vtk` (legacy VTK)
   * file formats.
   *
   * @param filename The name of the output file.
   * @param options The options for writing the VTU file. Defaults to an empty
   * struct which uses default compression and data mode.
   */
  void save(const std::string& filename, const VtuOptions& options = {}) const;

  /**
   * @brief Gets a constant reference to the mesh.
   * @return A constant reference to the stored mesh.
   */
  const auto& getMesh() const { return m_mesh; }

  /**
   * @brief Gets a constant reference to the generated VTK grids.
   * @return A constant reference to the vector of VTK unstructured grids.
   */
  const auto& getVtkGrids() const { return m_vtk_grids; }

 protected:
  const MeshDerived& m_mesh;

  std::vector<vtkSmartPointer<vtkUnstructuredGrid>> m_vtk_grids;
};

template <typename MeshDerived>
void MeshExporterBase<MeshDerived>::save(
    const std::string& filename, const VtuOptions& options) const {
  vtkNew<vtkAppendFilter> merged_grids;
  for (const auto& grid : m_vtk_grids) {
    merged_grids->AddInputData(grid);
  }
  merged_grids->MergePointsOff();
  merged_grids->Update();
  //
  if (filename.ends_with(".vtu")) {
    vtkNew<vtkXMLUnstructuredGridWriter> writer;
    writer->SetFileName(filename.c_str());
    writer->SetInputConnection(merged_grids->GetOutputPort());
    writer->SetCompressorType(options.compressor_type);
    writer->SetDataMode(options.data_mode);
    writer->Write();
  } else if (filename.ends_with(".vtk")) {
    vtkNew<vtkUnstructuredGridWriter> writer;
    writer->SetFileName(filename.c_str());
    writer->SetInputConnection(merged_grids->GetOutputPort());
    writer->SetFileTypeToASCII();
    writer->Write();
  } else {
    assert(false && "Unhandled output format");
    std::cout << "Unhandled output format" << std::endl;
  }
}

///////////////////////////////////////////////////////////////////////////////

/**
 * @brief Exports a single mesh as a single VTK grid.
 *
 * This class extends `MeshExporterBase` to handle a single mesh and convert it
 * into a single VTK unstructured grid. It provides methods to attach both
 * vertex and cell data to this grid. The constructor automatically builds the
 * grid based on the mesh's dimensionality.
 *
 * @tparam MeshDerived The derived mesh class.
 */
template <typename MeshDerived>
class MeshExporter : public MeshExporterBase<MeshDerived> {
 public:
  /**
   * @brief The float type used by the mesh.
   */
  using float_t = MeshDerived::float_t;
  /**
   * @brief The index type used by the mesh.
   */
  using index_t = MeshDerived::index_t;

  /**
   * @brief Constructs a `MeshExporter` for a given mesh.
   *
   * This constructor builds the VTK mesh and attaches any tags found in the
   * mesh's metadata.
   *
   * @param mesh The mesh to be exported.
   */
  explicit MeshExporter(const MeshDerived& mesh)
      : MeshExporterBase<MeshDerived>(mesh) {
    if (MeshDerived::self_dim == 2) {
      buildVtkMesh2D();
    } else if (MeshDerived::self_dim == 3) {
      buildVtkMesh3D();
    } else {
      assert(false && "NotImplemented");
    }
    for (const auto& [tag_name, tag] :
         mesh.getMeshTags().tags[MeshDerived::self_dim]) {
      attachCellData(tag_name, tag);
    }
  };

  /**
   * @brief Attaches a list of vertex data to the VTK grid.
   *
   * The data is attached to the points (vertices) of the grid, with each row
   * of the matrix being a separate data array (in column major format). That
   * is, data is contiguous across the same vertex list.
   *
   * @param label The base name for the data arrays. An index will be appended
   * for each row.
   * @param data_view A view of the matrix containing the vertex data.
   */
  void attachVertexData(
      const std::string& label,
      const Eigen::Map<const Eigen::Matrix<float_t, -1, -1>> data_view) const;
  /**
   * @brief Attaches a list of vertex data to the VTK grid.
   *
   * The data is attached to the points (vertices) of the grid, with each row
   * of the matrix being a separate data array (in column major format). That
   * is, data is contiguous across the same vertex list.
   *
   * @param label The base name for the data arrays. An index will be appended
   * for each row.
   * @param data The matrix containing the vertex data.
   */
  void attachVertexData(
      const std::string& label,
      const Eigen::Matrix<float_t, -1, -1>& data) const {
    attachVertexData(
        label, Eigen::Map<const Eigen::Matrix<float_t, -1, -1>>{
                   data.data(), data.rows(), data.cols()});
  };
  /**
   * @brief Attaches an instance of vertex data to the VTK grid.
   *
   * The data is attached to the points (vertices) of the grid, with each row
   * of the matrix being a separate data array (in column major format). That
   * is, data is contiguous across the same vertex list.
   *
   * @param label The base name for the data arrays. An index will be appended
   * for each row.
   * @param data The vector containing the vertex data.
   */
  void attachVertexData(
      const std::string& label, const std::vector<float_t>& data) const {
    attachVertexData(
        label, Eigen::Map<const Eigen::Matrix<float_t, -1, -1>>{
                   data.data(), 1, static_cast<Eigen::Index>(data.size())});
  }

  /**
   * @brief Attaches a vector of cell data to the VTK grid.
   *
   * @tparam DataType The type of the data (e.g., `double`, `int`).
   * @param label The name for the data array.
   * @param data_view A view of the vector containing the cell data.
   */
  template <typename DataType>
  void attachCellData(
      const std::string& label,
      const Eigen::Map<const Eigen::Vector<DataType, -1>> data_view) const;

  /**
   * @brief Attaches a vector of cell data to the VTK grid.
   *
   * @tparam DataType The type of the data (e.g., `double`, `int`).
   * @param label The name for the data array.
   * @param data The vector containing the cell data.
   */
  template <typename DataType>
  void attachCellData(
      const std::string& label, const std::vector<DataType>& data) const {
    attachCellData(
        label, Eigen::Map<const Eigen::Vector<DataType, -1>>{
                   data.data(), static_cast<Eigen::Index>(data.size())});
  }

 protected:
  /**
   * @brief Builds a 2D VTK mesh from the internal mesh data.
   *
   * This method creates a single `vtkUnstructuredGrid` representing the
   * 2D mesh, using `vtkPolygon` cells.
   */
  void buildVtkMesh2D();

  /**
   * @brief Builds a 3D VTK mesh from the internal mesh data.
   *
   * This method creates a single `vtkUnstructuredGrid` representing the
   * 3D mesh, using `vtkPolyhedron` cells.
   */
  void buildVtkMesh3D();
};

template <typename MeshDerived>
void MeshExporter<MeshDerived>::attachVertexData(
    const std::string& label,
    const Eigen::Map<const Eigen::Matrix<float_t, -1, -1>> data_view) const {
  assert(this->m_vtk_grids.size() == 1);
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  assert(
      data_view.cols() ==
      static_cast<Eigen::Index>(this->m_mesh.getVertexes().size()));
  for (Eigen::Index c = 0; c < data_view.rows(); ++c) {
    vtkNew<vtkFloatArray> scalar;
    const std::string curr_label = label + "_" + std::to_string(c);
    scalar->SetName(curr_label.c_str());
    for (Eigen::Index i = 0; i < data_view.cols(); ++i) {
      scalar->InsertNextValue(data_view(c, i));
    }
    vtk_unstructured_grid->GetPointData()->AddArray(scalar);
  }
}

template <typename MeshDerived>
template <typename DataType>
void MeshExporter<MeshDerived>::attachCellData(
    const std::string& label,
    const Eigen::Map<const Eigen::Vector<DataType, -1>> data_view) const {
  assert(this->m_vtk_grids.size() == 1);
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  assert(data_view.size() == (Eigen::Index)this->m_mesh.numCells());
  vtkNew<vtkFloatArray> scalar;
  scalar->SetName(label.c_str());
  for (Eigen::Index i = 0; i < data_view.size(); ++i) {
    scalar->InsertNextValue(data_view[i]);
  }
  vtk_unstructured_grid->GetCellData()->AddArray(scalar);
}

template <typename MeshDerived>
void MeshExporter<MeshDerived>::buildVtkMesh2D() {
  this->m_vtk_grids.resize(1);
  this->m_vtk_grids[0] = vtkSmartPointer<vtkUnstructuredGrid>::New();
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  // set vertices
  vtkNew<vtkPoints> points;
  for (const auto& point : this->m_mesh.getVertexes()) {
    points->InsertNextPoint(point[0], point[1], 0.0);
  }
  vtk_unstructured_grid->SetPoints(points);

  // set cells
  vtkNew<vtkCellArray> cells;
  for (index_t cell_id = 0; cell_id < this->m_mesh.numCells(); ++cell_id) {
    const auto cell = this->m_mesh.getCellToVtxMap().getRow(cell_id);
    vtkNew<vtkPolygon> vtk_cell;
    vtk_cell->GetPointIds()->SetNumberOfIds(cell.size());
    for (index_t i = 0; i < cell.size(); ++i) {
      vtk_cell->GetPointIds()->SetId(i, cell[i]);
    }
    cells->InsertNextCell(vtk_cell);
  }
  vtk_unstructured_grid->SetCells(VTK_POLYGON, cells);
}

template <typename MeshDerived>
void MeshExporter<MeshDerived>::buildVtkMesh3D() {
  this->m_vtk_grids.resize(1);
  this->m_vtk_grids[0] = vtkSmartPointer<vtkUnstructuredGrid>::New();
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  // set points
  vtkNew<vtkPoints> points;
  for (const auto& vtx : this->m_mesh.getVertexes()) {
    points->InsertNextPoint(vtx.data());
  }
  vtk_unstructured_grid->SetPoints(points);

  // set cells
  for (index_t cell_id = 0; cell_id < this->m_mesh.numCells(); ++cell_id) {
    const auto cell = this->m_mesh.getCellToVtxMap().getRow(cell_id);
    std::vector<vtkIdType> vtk_vtx_ids;
    for (index_t i = 0; i < cell.size(); ++i) {
      vtk_vtx_ids.push_back(cell[i]);
    }

    vtkNew<vtkIdList> faces;
    const index_t n_faces = this->m_mesh.getCellToFacetMap()[cell_id].size();

    for (index_t i = 0; i < n_faces; ++i) {
      const index_t face_id = this->m_mesh.getCellToFacetMap()[cell_id][i];
      const auto face_vtxs = this->m_mesh.getFacetToVtxMap()[face_id];
      const index_t face_size = face_vtxs.size();
      faces->InsertNextId(face_size);

      const auto fw_order =
          (this->m_mesh.getFacetToCellMap()[face_id][0] == cell_id);
      if (fw_order) {
        for (auto vid : face_vtxs) {
          faces->InsertNextId(vid);
        }
      } else {
        for (auto it = face_vtxs.end(); it != face_vtxs.begin();) {
          faces->InsertNextId(*(--it));
        }
      }
    }
    vtk_unstructured_grid->InsertNextCell(
        VTK_POLYHEDRON, cell.size(), vtk_vtx_ids.data(), n_faces,
        faces->GetPointer(0));
  }
}

///////////////////////////////////////////////////////////////////////////////

/**
 * @brief Exports a mesh as multiple VTK grids, one for each cell.
 *
 * This class extends `MeshExporterBase` to create a separate
 * `vtkUnstructuredGrid` for each cell (or element) of the original mesh. This
 * is useful for visualizing results that are defined on a per-cell basis,
 * especially when solving problems with discontinous methods.
 *
 * @tparam MeshDerived The derived mesh class.
 */
template <typename MeshDerived>
class MeshExporterSubmesh : public MeshExporterBase<MeshDerived> {
 public:
  /**
   * @brief The float type used by the mesh.
   */
  using float_t = MeshDerived::float_t;
  /**
   * @brief The index type used by the mesh.
   */
  using index_t = MeshDerived::index_t;

  /**
   * @brief Constructs a `MeshExporterSubmesh` for a given mesh.
   *
   * This constructor builds a separate sub-mesh (triangulation or
   * tetrahedralization) for each cell of the input mesh, ensuring that
   * each sub-mesh has at least a specified number of elements.
   *
   * @param mesh The mesh to be exported.
   * @param min_n_submesh_elem The minimum number of elements (triangles or
   * tetrahedra) to create for each sub-mesh.
   */
  MeshExporterSubmesh(const MeshDerived& mesh, std::size_t min_n_submesh_elem)
      : MeshExporterBase<MeshDerived>(mesh) {
    if (MeshDerived::self_dim == 2) {
      buildVtkMesh2D(min_n_submesh_elem);
    } else if (MeshDerived::self_dim == 3) {
      buildVtkMesh3D(min_n_submesh_elem);
    } else {
      assert(false && "NotImplemented");
    }

    std::vector<std::size_t> cell_id(this->m_vtk_grids.size());
    std::iota(cell_id.begin(), cell_id.end(), 0);
    attachCellData("CellID", cell_id);
    for (const auto& [tag_name, tag] :
         mesh.getMeshTags().tags[MeshDerived::self_dim]) {
      attachCellData(tag_name, tag);
    }
  };

  /**
   * @brief Attaches vertex data to the sub-meshes.
   *
   * This method handles vertex data that is structured per sub-mesh. The
   * data is added to each individual `vtkUnstructuredGrid` in the exporter.
   *
   * @param label The base name for the data arrays.
   * @param data The `CrsMap` containing the vertex data for each sub-mesh.
   */
  void attachVertexData(
      const std::string& label,
      const datastructure::CrsMap<float_t, index_t>& data) const;

  /**
   * @brief Attaches cell data to the sub-meshes.
   *
   * This method adds a single value to the cell data of each sub-mesh, based
   * on the `data_view` index. The value from the `data_view` at index `i` is
   * assigned to all cells of the `i`-th VTK grid.
   *
   * @tparam DataType The type of the data (e.g., `double`, `int`).
   * @param label The name for the data array.
   * @param data_view A view of the vector containing the cell data.
   */
  template <typename DataType>
  void attachCellData(
      const std::string& label,
      const Eigen::Map<const Eigen::Vector<DataType, -1>> data_view) const;

  /**
   * @brief Attaches cell data to the sub-meshes.
   *
   * @tparam DataType The type of the data (e.g., `double`, `int`).
   * @param label The name for the data array.
   * @param data The vector containing the cell data.
   */
  template <typename DataType>
  void attachCellData(
      const std::string& label, const std::vector<DataType>& data) const {
    attachCellData(
        label, Eigen::Map<const Eigen::Vector<DataType, -1>>{
                   data.data(), static_cast<Eigen::Index>(data.size())});
  }

 protected:
  /**
   * @brief Builds 2D sub-meshes from each cell.
   *
   * Each cell of the original mesh is triangulated into a separate VTK grid,
   * ensuring a minimum number of elements.
   *
   * @param min_n_submesh_elem The minimum number of triangles for each
   * sub-mesh.
   */
  void buildVtkMesh2D(std::size_t min_n_submesh_elem);

  /**
   * @brief Builds 3D sub-meshes from each cell.
   *
   * Each cell of the original mesh is tetrahedralized into a separate VTK
   * grid, ensuring a minimum number of elements.
   *
   * @param min_n_submesh_elem The minimum number of tetrahedra for each
   * sub-mesh.
   */
  void buildVtkMesh3D(std::size_t min_n_submesh_elem);
};

template <typename MeshDerived>
void MeshExporterSubmesh<MeshDerived>::attachVertexData(
    const std::string& label,
    const datastructure::CrsMap<float_t, index_t>& data) const {
  auto& grids = this->m_vtk_grids;

  assert(data.size() == static_cast<index_t>(grids.size()));
  for (std::size_t grid_id = 0; grid_id < grids.size(); ++grid_id) {
    auto grid = grids[grid_id];
    const auto cell_data = data[grid_id];
    assert(cell_data.size() % grid->GetNumberOfPoints() == 0);
    const auto block_size = cell_data.size() / grid->GetNumberOfPoints();

    for (Eigen::Index b = 0; b < block_size; ++b) {
      vtkNew<vtkFloatArray> scalar;
      const std::string curr_label = label + "_" + std::to_string(b);
      scalar->SetName(curr_label.c_str());
      for (index_t i = b; i < cell_data.size(); i += block_size) {
        scalar->InsertNextValue(cell_data[i]);
      }
      grid->GetPointData()->AddArray(scalar);
    }
  }
}

template <typename MeshDerived>
template <typename DataType>
void MeshExporterSubmesh<MeshDerived>::attachCellData(
    const std::string& label,
    const Eigen::Map<const Eigen::Vector<DataType, -1>> data_view) const {
  auto& grids = this->m_vtk_grids;
  assert(data_view.size() == static_cast<Eigen::Index>(grids.size()));
  for (std::size_t grid_id = 0; grid_id < grids.size(); ++grid_id) {
    auto grid = grids[grid_id];
    vtkNew<vtkFloatArray> scalar;
    scalar->SetName(label.c_str());
    for (vtkIdType i = 0; i < grid->GetNumberOfCells(); ++i) {
      scalar->InsertNextValue(data_view[grid_id]);
    }
    grid->GetCellData()->AddArray(scalar);
  }
}

template <typename MeshDerived>
void MeshExporterSubmesh<MeshDerived>::buildVtkMesh2D(
    std::size_t min_n_submesh_elem) {
  constexpr auto dim = MeshDerived::self_dim;
  if constexpr (dim == 2) {
    for (index_t cell_id = 0; cell_id < this->m_mesh.numCells(); ++cell_id) {
      this->m_vtk_grids.push_back(vtkSmartPointer<vtkUnstructuredGrid>::New());
      auto vtk_unstructured_grid = this->m_vtk_grids.back();

      Cell2D<double> cell(
          this->m_mesh, cell_id, CellInitFaces | CellInitMeasure);
      const auto max_area =
          cell.measure() / static_cast<double>(min_n_submesh_elem);
      auto options = Triangulation::s_triangle_default_options;
      options.maxarea = max_area;
      options.fixedarea = 1;
      Triangulation triangulation(cell, options);

      const auto pts = triangulation.getPointList();
      const auto tria = triangulation.getTriangleList();

      // set vertices
      vtkNew<vtkPoints> points;
      for (Eigen::Index i = 0; i < pts.cols(); ++i) {
        points->InsertNextPoint(pts(0, i), pts(1, i), 0.0);
      }
      vtk_unstructured_grid->SetPoints(points);

      // set cells
      vtkNew<vtkCellArray> cells;
      for (index_t tri_id = 0; tri_id < tria.cols(); ++tri_id) {
        vtkNew<vtkTriangle> vtk_cell;
        for (int32_t d = 0; d < 3; ++d) {
          vtk_cell->GetPointIds()->SetId(d, tria(d, tri_id));
        }
        cells->InsertNextCell(vtk_cell);
      }
      vtk_unstructured_grid->SetCells(VTK_TRIANGLE, cells);
    }
  }
}

template <typename MeshDerived>
void MeshExporterSubmesh<MeshDerived>::buildVtkMesh3D(
    std::size_t min_n_submesh_elem) {
  constexpr auto dim = MeshDerived::self_dim;
  if constexpr (dim == 3) {
    for (index_t cell_id = 0; cell_id < this->m_mesh.numCells(); ++cell_id) {
      this->m_vtk_grids.push_back(vtkSmartPointer<vtkUnstructuredGrid>::New());
      auto vtk_unstructured_grid = this->m_vtk_grids.back();
      const auto cell_options = CellInitFaces | CellInitMeasure;
      Cell3D<double, index_t> cell(this->m_mesh, cell_id, cell_options);
      const auto max_volume =
          cell.measure() / static_cast<double>(min_n_submesh_elem);
      assert(max_volume > 0);
      auto options = Tetrahedralization::s_tetgen_default_options;
      options.maxvolume = max_volume;
      options.fixedvolume = 1;
      options.maxvolume_length = std::pow(max_volume, 1. / 3.) / 3.;
      Tetrahedralization tetrahedralization(cell, false, options);

      const auto pts = tetrahedralization.getPointList();
      const auto tets = tetrahedralization.getTetrahedronList();

      // set points
      vtkNew<vtkPoints> points;
      for (Eigen::Index i = 0; i < pts.cols(); ++i) {
        points->InsertNextPoint(pts(0, i), pts(1, i), pts(2, i));
      }
      vtk_unstructured_grid->SetPoints(points);

      // set cells
      for (index_t tet_id = 0; tet_id < tets.cols(); ++tet_id) {
        vtkNew<vtkTetra> tetra;
        for (int32_t d = 0; d < 4; ++d) {
          tetra->GetPointIds()->SetId(d, tets(d, tet_id));
        }
        vtk_unstructured_grid->InsertNextCell(
            tetra->GetCellType(), tetra->GetPointIds());
      }
    }
  }
}

template <typename MeshType>
void exportMesh(const MeshType& mesh, const std::string& filename) {
  MeshExporter<MeshType> exporter(mesh);
  for (const auto& [tag_name, tag] :
       mesh.getMeshTags().tags[MeshType::self_dim]) {
    exporter.attachCellData(
        tag_name, std::vector<double>{tag.begin(), tag.end()});
  }
  exporter.save(filename);
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_EXPORTER_HPP_
