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
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_GEOMETRY_MESH_EXPORTER_HPP_
#define VULPES_GEOMETRY_MESH_EXPORTER_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <vtkAppendFilter.h>
#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkDoubleArray.h>
#include <vtkFieldData.h>
#include <vtkFloatArray.h>
#include <vtkIdList.h>
#include <vtkIntArray.h>
#include <vtkLongLongArray.h>
#include <vtkMPIController.h>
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
#include <vtkXMLPUnstructuredGridWriter.h>
#include <vtkXMLUnstructuredGridReader.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/kdtree.hpp"
#include "vulpes/geometry/mesh/mesh_2d.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/geometry/traits.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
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
 * @brief Specifies the precision for point coordinates in VTU files.
 *
 * This enum defines different precision levels for storing point coordinates,
 * which affects file size and geometric accuracy.
 */
enum CoordinatePrecision : std::uint8_t {
  /**
   * @brief 32-bit floating-point precision (float).
   *
   * Smaller file size, suitable for most applications.
   */
  Float32 = VTK_FLOAT,
  /**
   * @brief 64-bit floating-point precision (double).
   *
   * Larger file size, required for high-precision geometric applications.
   */
  Float64 = VTK_DOUBLE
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
  /**
   * @brief The precision for point coordinates.
   *
   * Defaults to Float32 for smaller file sizes. Set to Float64 for
   * high-precision geometric applications.
   */
  CoordinatePrecision coordinate_precision = CoordinatePrecision::Float64;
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
   * @param options Export options including precision settings.
   */
  explicit MeshExporterBase(
      const MeshDerived& mesh, const VtuOptions& options = {})
      : m_mesh(mesh), m_export_options(options) {};

  /**
   * @brief Saves the mesh data to a file.
   *
   * This method writes the internal VTK grid data to the specified filename.
   * It supports `.vtu` (VTK Unstructured Grid XML) and `.vtk` (legacy VTK)
   * file formats.
   *
   * @param filename The name of the output file.
   * @param options Optional override for writer options (compressor_type and
   * data_mode). If not provided, uses the options passed to the constructor.
   * Note: coordinate_precision cannot be changed here as it affects point
   * data already built in the VTK grids.
   */
  void save(
      const std::string& filename,
      const std::optional<VtuOptions>& options = std::nullopt) const;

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
  VtuOptions m_export_options;

  std::vector<vtkSmartPointer<vtkUnstructuredGrid>> m_vtk_grids;
  // Stores modified mesh if needed
  mutable std::optional<MeshDerived> m_modified_mesh;

  /**
   * @brief Saves the mesh data to a parallel VTU file.
   *
   * This method writes the internal VTK grid data using the parallel `.pvtu`
   * XML format. It is intended for `ParallelMesh` exporters.
   *
   * @param filename The name of the output `.pvtu` file.
   * @param write_options Writer options used for the output files.
   */
  void savePvtu(
      const std::string& filename, const VtuOptions& write_options) const;

  /**
   * @brief Initializes the mesh for export, modifying if necessary.
   *
   * If the mesh requires modification (e.g., closed periodic 2D mesh),
   * this creates a modified copy stored in m_modified_mesh for
   * use during export.
   */
  void initializeMeshForExport() const {
    // TODO: currently if mesh parallel all the periodic-mesh code is ignored
    if constexpr (MeshDerived::self_dim == 2 && !MeshDerived::parallel()) {
      if (shouldModifyPeriodicMesh(this->m_mesh)) {
        m_modified_mesh = reopenPeriodicMeshForExport(this->m_mesh);
      }
    }
  }

  /**
   * @brief Gets a reference to the mesh for export (original/modified).
   *
   * @return A const reference to either the original mesh or
   * the modified copy.
   */
  const MeshDerived& getMeshRef() const {
    if (m_modified_mesh.has_value()) {
      return *m_modified_mesh;
    }
    return this->m_mesh;
  }
};

template <typename MeshDerived>
void MeshExporterBase<MeshDerived>::save(
    const std::string& filename,
    const std::optional<VtuOptions>& options) const {
  // Use stored export options, or override with provided options
  const VtuOptions& write_options = options.value_or(m_export_options);

  if (filename.ends_with(".pvtu")) {
    if constexpr (MeshDerived::parallel()) {
      savePvtu(filename, write_options);
    } else {
      assert(false && ".pvtu output is only implemented for ParallelMesh");
      std::cout << ".pvtu output is only implemented for ParallelMesh"
                << std::endl;
    }
    return;
  }

  vtkNew<vtkAppendFilter> merged_grids;
  for (const auto& grid : m_vtk_grids) {
    merged_grids->AddInputData(grid);
  }
  merged_grids->MergePointsOff();
  merged_grids->Update();
  if (filename.ends_with(".vtu")) {
    vtkNew<vtkXMLUnstructuredGridWriter> writer;
    writer->SetFileName(filename.c_str());
    writer->SetInputConnection(merged_grids->GetOutputPort());
    writer->SetCompressorType(write_options.compressor_type);
    writer->SetDataMode(write_options.data_mode);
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

template <typename MeshDerived>
void MeshExporterBase<MeshDerived>::savePvtu(
    const std::string& filename, const VtuOptions& write_options) const {
  static_assert(
      MeshDerived::parallel(),
      "savePvtu is only implemented for ParallelMesh exporters.");

  vtkNew<vtkAppendFilter> merged_grids;
  for (const auto& grid : m_vtk_grids) {
    merged_grids->AddInputData(grid);
  }
  merged_grids->MergePointsOff();
  merged_grids->Update();

  // VTK MPI controller so the parallel XML writer can coordinate ranks.
  // Constructed and initialized once (kept static) and reused across calls
  // to avoid repeated MPI-init warnings on every save().
  static vtkNew<vtkMPIController> vtk_controller;
  static const bool controller_initialized = []() {
    vtk_controller->Initialize(nullptr, nullptr, 1);
    return true;
  }();
  (void)controller_initialized;

  vtkNew<vtkXMLPUnstructuredGridWriter> writer;
  // Set roles of ranks through controller
  // Only rank 0 writes the .pvtu summary file;
  // each rank writes its .vtu piece.
  writer->SetController(vtk_controller);
  writer->SetFileName(filename.c_str());
  writer->SetInputConnection(merged_grids->GetOutputPort());
  writer->SetNumberOfPieces(mpi::size());
  writer->SetStartPiece(mpi::rank());
  writer->SetEndPiece(mpi::rank());
  writer->SetCompressorType(write_options.compressor_type);
  writer->SetDataMode(write_options.data_mode);
  writer->Write();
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
   * @param options Export options including precision settings.
   */
  explicit MeshExporter(const MeshDerived& mesh, const VtuOptions& options = {})
      : MeshExporterBase<MeshDerived>(mesh, options) {
    // Initialize mesh for export (may create modified copy for
    // 2D periodic meshes)
    this->initializeMeshForExport();

    // MeshExporter builds a single shared-vertex grid (unlike
    // MeshExporterSubmesh, which resolves periodicity per-cell via Cell2D),
    // so a periodic ParallelMesh here would silently export wrong geometry
    // at the periodic boundary.
    if constexpr (MeshDerived::self_dim == 2 && MeshDerived::parallel()) {
      assert(
          !mesh2d::isPeriodic(mesh) &&
          ".pvtu/.vtu export of a periodic ParallelMesh is not supported");
      if (mesh2d::isPeriodic(mesh)) {
        std::cerr << "MeshExporter: periodic ParallelMesh export is not "
                     "supported; output geometry will be wrong at "
                     "periodic boundaries."
                  << std::endl;
      }
    }

    // Build VTK mesh based on dimension
    if constexpr (MeshDerived::self_dim == 2) {
      buildVtkMesh2D();
    } else if constexpr (MeshDerived::self_dim == 3) {
      buildVtkMesh3D();
    } else {
      static_assert(
          MeshDerived::self_dim == 2 || MeshDerived::self_dim == 3,
          "Only 2D and 3D meshes are supported.");
    }

    const auto& mesh_ref = this->getMeshRef();
    const auto& vtxs = mesh_ref.getVertexes();

    // Attach vertex tags (dimension 0)
    for (const auto& [tag_name, tag] : mesh_ref.getMeshTags().tags[0]) {
      if constexpr (MeshDerived::parallel()) {
        const auto num_exported_vtx =
            static_cast<std::size_t>(mesh_ref.nLocEntity(0));
        if (tag.size() == num_exported_vtx || tag.size() == vtxs.size()) {
          attachVertexData(tag_name, tag);
        }
      } else {
        if (tag.size() == vtxs.size()) {
          attachVertexData(tag_name, tag);
        }
      }
    }
    // Attach cell Global ID
    std::vector<index_t> cell_id;
    if constexpr (MeshDerived::parallel()) {
      cell_id.resize(mesh_ref.nOwnedCells());
      const auto& local_to_global =
          mesh_ref.localToGlobal(MeshDerived::self_dim);
      assert(local_to_global.size() >= cell_id.size());
      std::copy_n(local_to_global.begin(), cell_id.size(), cell_id.begin());
    } else {
      cell_id.resize(mesh_ref.numCells());
      std::iota(cell_id.begin(), cell_id.end(), index_t{0});
    }
    attachCellData("CellID", cell_id);
    // Attach OwnerRank
    if constexpr (MeshDerived::parallel()) {
      std::vector<int> owner_rank(mesh_ref.nOwnedCells(), mpi::rank());
      attachCellData("OwnerRank", owner_rank);
    }
    // Attach cell tags (dimension self_dim)
    const auto& cell_tags = mesh_ref.getMeshTags().tags[MeshDerived::self_dim];
    for (const auto& [tag_name, tag] : cell_tags) {
      const auto num_cells = static_cast<std::size_t>(mesh_ref.numCells());
      if constexpr (MeshDerived::parallel()) {
        const auto num_exported_cells =
            static_cast<std::size_t>(mesh_ref.nOwnedCells());

        if (tag.size() == num_exported_cells || tag.size() == num_cells) {
          attachCellData(tag_name, tag);
        }
      } else {
        if (tag.size() == num_cells) {
          attachCellData(tag_name, tag);
        }
      }
    }
    attachMetadata(mesh_ref);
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
   * @brief Attaches an instance of integer vertex data to the VTK grid.
   *
   * This is used for vertex tags which are typically stored as integers.
   *
   * @param label The name for the data array.
   * @param data The vector containing the integer vertex data.
   */
  void attachVertexData(
      const std::string& label, const std::vector<index_t>& data) const;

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

  /**
   * @brief Attaches metadata (field data) to the VTK grid.
   *
   * This method writes both double and integer metadata from the mesh
   * to the VTK grid's field data, preserving information like periodic
   * dimensions and other mesh-level attributes.
   */
  void attachMetadata(const MeshDerived& mesh) const;

 protected:
  /**
   * @brief Builds a 2D VTK mesh from the internal mesh data.
   *
   * This method creates a single `vtkUnstructuredGrid` representing the
   * 2D mesh, using `vtkPolygon` cells. Uses getMeshRef() to access the
   * appropriate mesh (original or modified).
   */
  void buildVtkMesh2D();

  /**
   * @brief Builds a 3D VTK mesh from the internal mesh data.
   *
   * This method creates a single `vtkUnstructuredGrid` representing the
   * 3D mesh, using `vtkPolyhedron` cells. Uses getMeshRef() to access the
   * appropriate mesh (original or modified).
   */
  void buildVtkMesh3D();
};

// Handles multi-component floating-point vertex data
// (e.g., coordinates, vectors).
template <typename MeshDerived>
void MeshExporter<MeshDerived>::attachVertexData(
    const std::string& label,
    const Eigen::Map<const Eigen::Matrix<float_t, -1, -1>> data_view) const {
  assert(this->m_vtk_grids.size() == 1);
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  Eigen::Index num_values_to_write = data_view.cols();
  if constexpr (MeshDerived::parallel()) {
    const auto num_exported_vtx =
        static_cast<Eigen::Index>(this->getMeshRef().nLocEntity(0));
    assert(
        data_view.cols() == num_exported_vtx ||
        data_view.cols() ==
            static_cast<Eigen::Index>(this->getMeshRef().getVertexes().size()));
    num_values_to_write = num_exported_vtx;
  } else {
    assert(
        data_view.cols() ==
        static_cast<Eigen::Index>(this->getMeshRef().getVertexes().size()));
  }
  for (Eigen::Index c = 0; c < data_view.rows(); ++c) {
    vtkNew<vtkFloatArray> scalar;
    const std::string curr_label =
        (data_view.rows() == 1) ? label : (label + "_" + std::to_string(c));
    scalar->SetName(curr_label.c_str());

    for (Eigen::Index i = 0; i < num_values_to_write; ++i) {
      scalar->InsertNextValue(data_view(c, i));
    }
    vtk_unstructured_grid->GetPointData()->AddArray(scalar);
  }
}

// Handles integer vertex data (e.g., vertex indices, tags).
template <typename MeshDerived>
void MeshExporter<MeshDerived>::attachVertexData(
    const std::string& label, const std::vector<index_t>& data) const {
  assert(this->m_vtk_grids.size() == 1);
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  std::size_t num_values_to_write = data.size();
  if constexpr (MeshDerived::parallel()) {
    const auto num_exported_vtx =
        static_cast<std::size_t>(this->getMeshRef().nLocEntity(0));
    assert(
        data.size() == num_exported_vtx ||
        data.size() == this->getMeshRef().getVertexes().size());
    num_values_to_write = num_exported_vtx;
  } else {
    assert(data.size() == this->getMeshRef().getVertexes().size());
  }

  auto add = [&](auto& scalar) {
    scalar->SetName(label.c_str());
    for (std::size_t i = 0; i < num_values_to_write; ++i) {
      scalar->InsertNextValue(data[i]);
    }
    vtk_unstructured_grid->GetPointData()->AddArray(scalar);
  };

  if constexpr (std::is_integral_v<index_t> && sizeof(index_t) <= 4) {
    vtkNew<vtkIntArray> scalar;
    add(scalar);
  } else if constexpr (std::is_integral_v<index_t> && sizeof(index_t) == 8) {
    vtkNew<vtkLongLongArray> scalar;
    add(scalar);
  } else {
    static_assert(
        std::is_integral_v<index_t>,
        "MeshExporter vertex integer data requires integral index_t");
  }
}

template <typename MeshDerived>
template <typename DataType>
void MeshExporter<MeshDerived>::attachCellData(
    const std::string& label,
    const Eigen::Map<const Eigen::Vector<DataType, -1>> data_view) const {
  assert(this->m_vtk_grids.size() == 1);
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  Eigen::Index num_values_to_write = data_view.size();
  if constexpr (MeshDerived::parallel()) {
    const auto num_exported_cells =
        static_cast<Eigen::Index>(this->getMeshRef().nOwnedCells());
    assert(
        data_view.size() == num_exported_cells ||
        data_view.size() ==
            static_cast<Eigen::Index>(this->getMeshRef().numCells()));
    num_values_to_write = num_exported_cells;
  } else {
    assert(
        data_view.size() ==
        static_cast<Eigen::Index>(this->getMeshRef().numCells()));
  }
  auto add = [&](auto& arr) {
    arr->SetName(label.c_str());
    for (Eigen::Index i = 0; i < num_values_to_write; ++i) {
      arr->InsertNextValue(data_view[i]);
    }
    vtk_unstructured_grid->GetCellData()->AddArray(arr);
  };
  if constexpr (std::is_same_v<DataType, double>) {
    vtkNew<vtkDoubleArray> arr;
    add(arr);
  } else if constexpr (std::is_integral_v<DataType> && sizeof(DataType) <= 4) {
    vtkNew<vtkIntArray> arr;
    add(arr);
  } else if constexpr (std::is_integral_v<DataType> && sizeof(DataType) == 8) {
    vtkNew<vtkLongLongArray> arr;
    add(arr);
  } else {
    vtkNew<vtkFloatArray> arr;
    add(arr);
  }
  // This is probably a leftover that needs to be removed
  // once I am sure i will remove
  // vtk_unstructured_grid->GetCellData()->AddArray(scalar);
}

template <typename MeshDerived>
void MeshExporter<MeshDerived>::attachMetadata(const MeshDerived& mesh) const {
  assert(this->m_vtk_grids.size() == 1);
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  const auto& metadata = mesh.getMetadata();

  // Attach double metadata
  for (const auto& [name, values] : metadata.doubles) {
    vtkNew<vtkDoubleArray> array;
    array->SetName(name.c_str());
    array->SetNumberOfComponents(1);
    array->SetNumberOfTuples(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      array->SetValue(i, values[i]);
    }
    vtk_unstructured_grid->GetFieldData()->AddArray(array);
  }

  // Attach integer metadata
  for (const auto& [name, values] : metadata.ints) {
    vtkNew<vtkLongLongArray> array;
    array->SetName(name.c_str());
    array->SetNumberOfComponents(1);
    array->SetNumberOfTuples(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
      array->SetValue(i, static_cast<int64_t>(values[i]));
    }
    vtk_unstructured_grid->GetFieldData()->AddArray(array);
  }
}

template <typename MeshDerived>
void MeshExporter<MeshDerived>::buildVtkMesh2D() {
  this->m_vtk_grids.resize(1);
  this->m_vtk_grids[0] = vtkSmartPointer<vtkUnstructuredGrid>::New();
  auto vtk_unstructured_grid = this->m_vtk_grids[0];
  // set vertices
  vtkNew<vtkPoints> points;
  points->SetDataType(this->m_export_options.coordinate_precision);
  const auto& mesh_ref = this->getMeshRef();
  const auto& vtxs = mesh_ref.getVertexes();
  if constexpr (MeshDerived::parallel()) {
    // ParallelMesh stores owned/local vertices first, followed by ghost-only
    // vertices. The 2D parallel export writes only the owned/local prefix.
    for (index_t vtx_id = 0; vtx_id < mesh_ref.nLocEntity(0); ++vtx_id) {
      const auto& point = vtxs[vtx_id];
      points->InsertNextPoint(point[0], point[1], 0.0);
    }
  } else {
    for (const auto& point : vtxs) {
      points->InsertNextPoint(point[0], point[1], 0.0);
    }
  }
  vtk_unstructured_grid->SetPoints(points);
  // set cells
  vtkNew<vtkCellArray> cells;
  const index_t num_cells = [&mesh_ref]() -> index_t {
    // ParallelMesh stores owned/local cells first, followed by ghost-only
    // cells. The 2D parallel export writes only the owned/local prefix.
    if constexpr (MeshDerived::parallel()) {
      return mesh_ref.nOwnedCells();
    } else {
      return mesh_ref.numCells();
    }
  }();
  for (index_t cell_id = 0; cell_id < num_cells; ++cell_id) {
    const auto cell = mesh_ref.getCellToVtxMap().getRow(cell_id);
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
  const auto& mesh_ref = this->getMeshRef();
  const auto& vtxs = mesh_ref.getVertexes();
  // set points
  vtkNew<vtkPoints> points;
  points->SetDataType(this->m_export_options.coordinate_precision);
  if constexpr (MeshDerived::parallel()) {
    // ParallelMesh stores owned/local vertices first, followed by ghost-only
    // vertices. The 3D parallel export writes only the owned/local prefix.
    for (index_t vtx_id = 0; vtx_id < mesh_ref.nLocEntity(0); ++vtx_id) {
      const auto& point = vtxs[vtx_id];
      points->InsertNextPoint(point.data());
    }
  } else {
    for (const auto& point : vtxs) {
      points->InsertNextPoint(point.data());
    }
  }
  vtk_unstructured_grid->SetPoints(points);
  // set cells
  const index_t num_cells = [&mesh_ref]() -> index_t {
    // ParallelMesh stores owned/local cells first, followed by ghost-only
    // cells. The 3D parallel export writes only the owned/local prefix.
    if constexpr (MeshDerived::parallel()) {
      return mesh_ref.nOwnedCells();
    } else {
      return mesh_ref.numCells();
    }
  }();
  for (index_t cell_id = 0; cell_id < num_cells; ++cell_id) {
    const auto cell = mesh_ref.getCellToVtxMap().getRow(cell_id);
    std::vector<vtkIdType> vtk_vtx_ids;
    for (index_t i = 0; i < cell.size(); ++i) {
      vtk_vtx_ids.push_back(cell[i]);
    }
    vtkNew<vtkIdList> faces;
    const auto& facet_map = mesh_ref.getCellToFacetMap();
    const index_t n_faces = facet_map[cell_id].size();
    for (index_t i = 0; i < n_faces; ++i) {
      const index_t face_id = facet_map[cell_id][i];
      const auto face_vtxs = mesh_ref.getFacetToVtxMap()[face_id];
      const index_t face_size = face_vtxs.size();
      faces->InsertNextId(face_size);

      const auto fw_order =
          (mesh_ref.getFacetToCellMap()[face_id][0] == cell_id);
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
   * @param min_n_submesh_elem The minimum number of elements
   * (triangles or tetrahedra) to create for each sub-mesh.
   * @param options Export options including precision settings.
   */
  MeshExporterSubmesh(
      const MeshDerived& mesh,
      std::size_t min_n_submesh_elem,
      const VtuOptions& options = {})
      : MeshExporterBase<MeshDerived>(mesh, options) {
    // Initialize mesh for export (may create modified copy for
    // 2D periodic meshes)
    this->initializeMeshForExport();

    if constexpr (MeshDerived::self_dim == 2) {
      buildVtkMesh2D(min_n_submesh_elem);
    } else if constexpr (MeshDerived::self_dim == 3) {
      buildVtkMesh3D(min_n_submesh_elem);
    } else {
      static_assert(
          MeshDerived::self_dim == 2 || MeshDerived::self_dim == 3,
          "Only 2D and 3D meshes are supported.");
    }

    // Attach global CellID
    std::vector<index_t> cell_id(this->m_vtk_grids.size());
    if constexpr (MeshDerived::parallel()) {
      const auto& local_to_global =
          this->getMeshRef().localToGlobal(MeshDerived::self_dim);
      assert(local_to_global.size() >= this->m_vtk_grids.size());
      std::copy_n(local_to_global.begin(), cell_id.size(), cell_id.begin());
    } else {
      std::iota(cell_id.begin(), cell_id.end(), index_t{0});
    }
    attachCellData("CellID", cell_id);
    // Attach OwnerRank
    if constexpr (MeshDerived::parallel()) {
      std::vector<int> owner_rank(this->m_vtk_grids.size(), mpi::rank());
      attachCellData("OwnerRank", owner_rank);
    }
    // Attach cell tags
    for (const auto& [tag_name, tag] :
         this->getMeshRef().getMeshTags().tags[MeshDerived::self_dim]) {
      const auto& mesh_ref = this->getMeshRef();
      const auto num_cells = static_cast<std::size_t>(mesh_ref.numCells());
      if constexpr (MeshDerived::parallel()) {
        const auto num_exported_cells =
            static_cast<std::size_t>(mesh_ref.nOwnedCells());
        if (tag.size() == num_exported_cells || tag.size() == num_cells) {
          attachCellData(tag_name, tag);
        }
      } else {
        if (tag.size() == num_cells) {
          attachCellData(tag_name, tag);
        }
      }
    }
    // TODO: attachMetadata() is completely missing in MeshExporterSubmesh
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
  if constexpr (MeshDerived::parallel()) {
    assert(
        data.size() == static_cast<index_t>(grids.size()) ||
        data.size() == this->getMeshRef().numCells());
  } else {
    assert(data.size() == static_cast<index_t>(grids.size()));
  }
  for (std::size_t grid_id = 0; grid_id < grids.size(); ++grid_id) {
    auto grid = grids[grid_id];
    const auto cell_data = data[grid_id];
    assert(cell_data.size() % grid->GetNumberOfPoints() == 0);
    const auto block_size = cell_data.size() / grid->GetNumberOfPoints();

    for (Eigen::Index b = 0; b < block_size; ++b) {
      vtkNew<vtkFloatArray> scalar;
      const std::string curr_label =
          (block_size == 1) ? label : (label + "_" + std::to_string(b));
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
  if constexpr (MeshDerived::parallel()) {
    assert(
        data_view.size() == static_cast<Eigen::Index>(grids.size()) ||
        data_view.size() ==
            static_cast<Eigen::Index>(this->getMeshRef().numCells()));
  } else {
    assert(data_view.size() == static_cast<Eigen::Index>(grids.size()));
  }
  for (std::size_t grid_id = 0; grid_id < grids.size(); ++grid_id) {
    auto grid = grids[grid_id];
    auto add = [&](auto& arr) {
      arr->SetName(label.c_str());
      for (vtkIdType i = 0; i < grid->GetNumberOfCells(); ++i) {
        arr->InsertNextValue(data_view[grid_id]);
      }
      grid->GetCellData()->AddArray(arr);
    };
    if constexpr (std::is_same_v<DataType, double>) {
      vtkNew<vtkDoubleArray> arr;
      add(arr);
    } else if constexpr (
        std::is_integral_v<DataType> && sizeof(DataType) <= 4) {
      vtkNew<vtkIntArray> arr;
      add(arr);
    } else if constexpr (
        std::is_integral_v<DataType> && sizeof(DataType) == 8) {
      vtkNew<vtkLongLongArray> arr;
      add(arr);
    } else {
      vtkNew<vtkFloatArray> arr;
      add(arr);
    }
  }
}

template <typename MeshDerived>
void MeshExporterSubmesh<MeshDerived>::buildVtkMesh2D(
    std::size_t min_n_submesh_elem) {
  const auto& mesh_ref = this->getMeshRef();
  const index_t num_cells = [&mesh_ref]() -> index_t {
    // ParallelMesh stores owned/local cells first, followed by ghost-only
    // cells. The submesh export writes only the owned/local prefix.
    if constexpr (MeshDerived::parallel()) {
      return mesh_ref.nOwnedCells();
    } else {
      return mesh_ref.numCells();
    }
  }();
  for (index_t cell_id = 0; cell_id < num_cells; ++cell_id) {
    this->m_vtk_grids.push_back(vtkSmartPointer<vtkUnstructuredGrid>::New());
    auto vtk_unstructured_grid = this->m_vtk_grids.back();

    Cell2D<double> cell(mesh_ref, cell_id, CellInitFaces | CellInitMeasure);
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
    if (this->m_export_options.coordinate_precision ==
        CoordinatePrecision::Float64) {
      points->SetDataType(VTK_DOUBLE);
    }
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

template <typename MeshDerived>
void MeshExporterSubmesh<MeshDerived>::buildVtkMesh3D(
    std::size_t min_n_submesh_elem) {
  const auto& mesh_ref = this->getMeshRef();
  const index_t num_cells = [&mesh_ref]() -> index_t {
    // ParallelMesh stores owned/local cells first, followed by ghost-only
    // cells. The submesh export writes only the owned/local prefix.
    if constexpr (MeshDerived::parallel()) {
      return mesh_ref.nOwnedCells();
    } else {
      return mesh_ref.numCells();
    }
  }();
  for (index_t cell_id = 0; cell_id < num_cells; ++cell_id) {
    this->m_vtk_grids.push_back(vtkSmartPointer<vtkUnstructuredGrid>::New());
    auto vtk_unstructured_grid = this->m_vtk_grids.back();
    const auto cell_options = CellInitFaces | CellInitMeasure;
    Cell3D<double, index_t> cell(mesh_ref, cell_id, cell_options);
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
    if (this->m_export_options.coordinate_precision ==
        CoordinatePrecision::Float64) {
      points->SetDataType(VTK_DOUBLE);
    }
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

template <typename MeshType>
void exportMesh(const MeshType& mesh, const std::string& filename) {
  MeshExporter<MeshType> exporter(mesh);
  exporter.save(filename);
}

///////////////////////////////////////////////////////////////////////////////
// PERIODIC MESH RELATED TOOLS
///////////////////////////////////////////////////////////////////////////////

/**
 * @brief Determines if a periodic mesh should be modified for export.
 *
 * A 2D mesh should be modified if it is a closed periodic mesh that would
 * benefit from reopening for better visualization. Checks if the mesh is
 * periodic and in the closed state (has MeshPeriodicTopologyClosed = 1).
 *
 * @tparam MeshDerived The derived mesh class.
 * @param mesh The mesh to check.
 * @return true if the mesh should be modified, false otherwise.
 */
template <typename MeshDerived>
bool shouldModifyPeriodicMesh(const MeshDerived& mesh) {
  // Only modify 2D periodic meshes
  if (MeshDerived::self_dim != 2) {
    return false;
  }

  const auto& md = mesh.getMetadata();

  // Check if mesh has periodic metadata indicating it's closed
  if (!md.ints.contains("MeshPeriodicTopologyClosed")) {
    return false;  // Not a periodic mesh
  }

  const auto closed_status = md.ints.at("MeshPeriodicTopologyClosed").front();
  // true if closed, false if already open
  return closed_status == 1;
}

/**
 * @brief Reopens a closed 2D periodic mesh for export.
 *
 * This function creates a copy of the input mesh and reopens its periodic
 * topology by restoring ghost cells. Only called for 2D periodic meshes
 * that are in the closed state.
 *
 * @tparam ScalarType The scalar type of the mesh (typically double).
 * @tparam IndexType The index type of the mesh.
 * @param mesh The closed periodic 2D mesh to reopen.
 * @return A reopened copy of the input mesh with periodic ghost cells restored.
 */
template <typename ScalarType, typename IndexType>
Mesh2D<ScalarType, IndexType> reopenPeriodicMeshForExport(
    const Mesh2D<ScalarType, IndexType>& mesh) {
  // Ensure mesh is closed before reopening
  const auto& md = mesh.getMetadata();
  assert(md.ints.contains("MeshPeriodicTopologyClosed"));
  assert(md.ints.at("MeshPeriodicTopologyClosed").front() == 1);
  (void)md;  // Avoid unused variable warning when asserts are disabled

  Mesh2D<ScalarType, IndexType> reopened_mesh = mesh;  // Copy the mesh

  // Call openPeriodicTopology to restore ghost cells
  reopened_mesh = vulpes::geometry::mesh2d::openPeriodicTopology(reopened_mesh);
  return reopened_mesh;
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_EXPORTER_HPP_
