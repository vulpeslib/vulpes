// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#ifndef VULPES_GEOMETRY_MESH_MESH_3D_HPP_
#define VULPES_GEOMETRY_MESH_MESH_3D_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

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
#include <vtkType.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/kdtree.hpp"
#include "vulpes/geometry/mesh/mesh_base.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
class Mesh3D : public MeshBase<
                   FloatType,
                   IndexType,
                   3,
                   3,
                   Mesh3D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 3>;
  using BaseType =
      MeshBase<FloatType, IndexType, 3, 3, Mesh3D<FloatType, IndexType>>;
  using typename BaseType::CellToVtxMap;
  using typename BaseType::CellToVtxMapUncompressed;
  // for each cell a vector with the vertex indices of each face of that cell
  // (like in VTU and voro++)
  using CellsFaceVtxsUncompressed = std::vector<std::vector<IndexType>>;
  using typename BaseType::CellToEdgeMap;
  using typename BaseType::EdgeToCellMap;
  using typename BaseType::EdgeToVtxMap;
  using typename BaseType::EdgeVtxs;

  Mesh3D() = default;

  explicit Mesh3D(
      const std::vector<SelfPoint>& vertexes,
      const CellToVtxMapUncompressed& cell_vertices,
      const CellsFaceVtxsUncompressed& cells_face_vtxs) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildFacetToCellAndFacetToVertex(cells_face_vtxs);
    this->buildInternalMaps();
    buildEdgeMaps();
  }

  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar& static_cast<BaseType&>(*this);
    ar & m_cell_to_edge;
    ar & m_edge_to_cell;
    ar & m_edge_to_vtx;
  }

  friend bool operator==(const Mesh3D& lhs, const Mesh3D& rhs) {
    return (static_cast<const BaseType&>(lhs) ==
            static_cast<const BaseType&>(rhs)) &&
           (lhs.m_cell_to_edge == rhs.m_cell_to_edge) &&
           (lhs.m_edge_to_cell == rhs.m_edge_to_cell) &&
           (lhs.m_edge_to_vtx == rhs.m_edge_to_vtx);
  }

  EdgeToVtxMap& getEdgeToVtxMap() { return m_edge_to_vtx; }
  const EdgeToVtxMap& getEdgeToVtxMap() const { return m_edge_to_vtx; }

  CellToEdgeMap& getCellToEdgeMap() { return m_cell_to_edge; }
  const CellToEdgeMap& getCellToEdgeMap() const { return m_cell_to_edge; }

  EdgeToCellMap& getEdgeToCellMap() { return m_edge_to_cell; }
  const EdgeToCellMap& getEdgeToCellMap() const { return m_edge_to_cell; }

  void outputVTU(
      const std::string& filename, const VtuOptions& options = {}) const;

  constexpr IndexType nEntity(std::size_t dim) const {
    if (dim == 0) {
      return this->getVertexes().size();
    } else if (dim == 1) {
      return this->getEdgeToCellMap().size();
    } else if (dim == 2) {
      return this->getFacetToCellMap().size();
    } else if (dim == 3) {
      assert(this->m_cell_to_facet.size() == this->m_dual_graph.size());
      return this->getDualMap().size();
    } else {
      assert(false);
      return -1;
    }
  }

  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    if constexpr (dim == 0) {
      return this->getVtxToCellMap();
    } else if constexpr (dim == 1) {
      return this->getEdgeToCellMap();
    } else if constexpr (dim == 2) {
      return this->getFacetToCellMap();
    } else {
      static_assert(dim * 0);
    }
  }

 protected:
  // necessitates also m_cell_to_vtx
  void buildFacetToCellAndFacetToVertex(
      const CellsFaceVtxsUncompressed& cells_face_vtxs);
  void buildEdgeMaps();

  // handy for building the C2E and E2C maps
  EdgeToVtxMap m_edge_to_vtx;
  // needed by the dof handler
  CellToEdgeMap m_cell_to_edge;
  EdgeToCellMap m_edge_to_cell;
};

template <typename FloatType, typename IndexType>
void Mesh3D<FloatType, IndexType>::buildFacetToCellAndFacetToVertex(
    const CellsFaceVtxsUncompressed& cells_face_vtxs) {
  // the three vtxs in the face with smallest id, define uniquely a face
  using FaceKey = std::array<IndexType, 3>;
  std::map<FaceKey, IndexType> unique_faces;
  datastructure::CrsMapUncompressed<IndexType> face_to_vtxs;
  this->m_facet_to_cell.clear();
  for (size_t cell_id = 0; cell_id < cells_face_vtxs.size(); ++cell_id) {
    // make a copy that can be modified to partial sort
    auto face_vtxs = cells_face_vtxs[cell_id];
    size_t count = 0;
    while (count < face_vtxs.size()) {
      //
      size_t face_size = face_vtxs[count];
      count++;
      //
      assert(count + face_size <= face_vtxs.size());
      std::partial_sort(
          &face_vtxs[count], &face_vtxs[count + 3],
          &face_vtxs[count + face_size]);
      const auto face_key =
          FaceKey{face_vtxs[count], face_vtxs[count + 1], face_vtxs[count + 2]};
      const auto [it, inserted] =
          unique_faces.emplace(face_key, this->m_facet_to_cell.size());
      const auto face_id = it->second;
      //
      if (face_id >= (IndexType)this->m_facet_to_cell.size()) {
        this->m_facet_to_cell.resize(face_id + 1, {-1, -1});
      }
      auto& facet_cells = this->m_facet_to_cell[face_id];
      if (facet_cells[0] == -1) {
        facet_cells[0] = cell_id;
      } else {
        facet_cells[1] = cell_id;
        // if the input data is consistent, at most each face is visited twice
        // thus we can remove the element from the map (reducing the size)
        unique_faces.erase(it);
      }
      if (inserted) {
        for (size_t i = 0; i < face_size; ++i) {
          face_to_vtxs.getRow(face_id).push_back(
              cells_face_vtxs[cell_id][count + i]);
        }
      }
      count += face_size;
    }
  }
  this->m_facet_to_vtx = face_to_vtxs.template compress<IndexType>();
}

template <typename FloatType, typename IndexType>
void Mesh3D<FloatType, IndexType>::buildEdgeMaps() {
  // compute edge to vertex by loop on all the faces vertices

  std::unordered_map<EdgeVtxs, IndexType, decltype([](const auto& key) {
                       return key[0];
                     })>
      vtx_to_edge;
  datastructure::CrsMapUncompressed<IndexType> cell_to_edge;
  const auto n_faces = this->m_facet_to_vtx.size();
  for (IndexType face_id = 0; face_id < n_faces; ++face_id) {
    const auto face_vtxs = this->m_facet_to_vtx[face_id];
    for (IndexType i = 0; i < face_vtxs.size(); ++i) {
      const IndexType v1 = face_vtxs[i];
      const IndexType v2 = face_vtxs[(i + 1) % face_vtxs.size()];
      const IndexType vmin = std::min(v1, v2);
      const IndexType vmax = std::max(v1, v2);
      const auto [it, inserted] = vtx_to_edge.emplace(
          EdgeVtxs{vmin, vmax}, static_cast<IndexType>(vtx_to_edge.size()));
      const IndexType edge_id = it->second;

      // update cell to edge
      if (inserted) {
        for (const auto cell_id : this->m_facet_to_cell[face_id]) {
          if (cell_id != -1) {
            cell_to_edge.getRow(cell_id).push_back(edge_id);
          }
        }
      }
    }
  }

  // compress edge to vertex and cell to edge
  m_edge_to_vtx.resize(vtx_to_edge.size());
  for (const auto& [edge_vtx, edge_id] : vtx_to_edge) {
    m_edge_to_vtx[edge_id] = edge_vtx;
  }
  m_cell_to_edge = cell_to_edge.template compress<IndexType>();

  // invert cell to edge
  datastructure::CrsMapUncompressed<IndexType> edge_to_cell;
  for (IndexType cell_id = 0; cell_id < m_cell_to_edge.size(); ++cell_id) {
    const IndexType n_edges = m_cell_to_edge.getRow(cell_id).size();
    for (IndexType edge_id = 0; edge_id < n_edges; ++edge_id) {
      edge_to_cell.getRow(m_cell_to_edge(cell_id, edge_id)).push_back(cell_id);
    }
  }
  m_edge_to_cell = edge_to_cell.template compress<IndexType>();
}

template <typename FloatType, typename IndexType>
void Mesh3D<FloatType, IndexType>::outputVTU(
    const std::string& filename, const VtuOptions& options) const {
  vtkNew<vtkUnstructuredGrid> unstructured_grid;
  // set points
  vtkNew<vtkPoints> points;
  for (const auto& vtx : this->m_vertexes) {
    points->InsertNextPoint(vtx.data());
  }
  unstructured_grid->SetPoints(points);

  // set cells
  for (IndexType cell_id = 0; cell_id < this->m_cell_to_vtx.size(); ++cell_id) {
    const auto cell = this->m_cell_to_vtx.getRow(cell_id);
    std::vector<vtkIdType> vtk_vtx_ids;
    for (IndexType i = 0; i < cell.size(); ++i) {
      vtk_vtx_ids.push_back(cell[i]);
    }

    vtkNew<vtkIdList> faces;
    const IndexType n_faces = this->m_cell_to_facet[cell_id].size();

    for (IndexType i = 0; i < n_faces; ++i) {
      const IndexType face_id = this->m_cell_to_facet[cell_id][i];
      const IndexType face_size = this->m_facet_to_vtx[face_id].size();
      faces->InsertNextId(face_size);

      for (IndexType j = 0; j < face_size; ++j) {
        faces->InsertNextId(this->m_facet_to_vtx[face_id][j]);
      }
    }
    unstructured_grid->InsertNextCell(
        VTK_POLYHEDRON, cell.size(), vtk_vtx_ids.data(), n_faces,
        faces->GetPointer(0));
  }

  // add a scalar
  vtkNew<vtkFloatArray> scalar;
  scalar->SetName("ScalarField");
  for (const auto& vtx : this->m_vertexes) {
    scalar->InsertNextValue(vtx[0] + vtx[1] + vtx[2]);
  }
  unstructured_grid->GetPointData()->SetScalars(scalar);

  // add a cell data
  vtkNew<vtkIntArray> integer;
  integer->SetName("ID");
  for (IndexType i = 0; i < this->numCells(); ++i) {
    integer->InsertNextValue(i % 4);
  }
  unstructured_grid->GetPointData()->SetScalars(scalar);
  unstructured_grid->GetCellData()->AddArray(integer);

  // save
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName(filename.c_str());
  writer->SetInputData(unstructured_grid);
  writer->SetCompressorType(options.compressor_type);
  writer->SetDataMode(options.data_mode);
  writer->Write();
}

namespace mesh3d {
template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> readVTU(
    const std::string& filename, bool /*check_vtxs_unique = true*/) {
  // read file
  vtkNew<vtkXMLUnstructuredGridReader> reader;
  reader->SetFileName(filename.c_str());
  reader->Update();
  const vtkSmartPointer<vtkUnstructuredGrid> unstructured_grid =
      reader->GetOutput();

  // get points
  std::vector<Point<FloatType, 3>> mesh_vtxs;
  vtkPoints* points = unstructured_grid->GetPoints();
  mesh_vtxs.resize(points->GetNumberOfPoints());
  for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i) {
    const double* point = points->GetPoint(i);
    mesh_vtxs[i][0] = point[0];
    mesh_vtxs[i][1] = point[1];
    mesh_vtxs[i][2] = point[2];
  }

  // get cells
  datastructure::CrsMapUncompressed<IndexType> cell_vtxs;
  std::vector<std::vector<IndexType>> cells_face_idxs;
  const vtkIdType n_cells = unstructured_grid->GetNumberOfCells();
  for (vtkIdType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);
    assert(cell->GetCellType() == VTK_POLYHEDRON);

    // build cell vertexes
    vtkIdList* point_ids = cell->GetPointIds();
    for (vtkIdType j = 0; j < cell->GetNumberOfPoints(); ++j) {
      cell_vtxs.getRow(i).push_back(point_ids->GetId(j));
    }

    // build faces connectivity
    cells_face_idxs.emplace_back();
    const vtkIdType n_faces = cell->GetNumberOfFaces();
    const vtkIdType* face_vtxs_stream = cell->GetFaces();
    assert(face_vtxs_stream[0] == n_faces);
    size_t ptr = 1;
    for (vtkIdType k = 0; k < n_faces; ++k) {
      const vtkIdType n_face_vtxs = face_vtxs_stream[ptr++];
      cells_face_idxs.back().push_back(n_face_vtxs);
      for (vtkIdType j = 0; j < n_face_vtxs; ++j) {
        const vtkIdType vtx_id = face_vtxs_stream[ptr++];
        cells_face_idxs.back().push_back(vtx_id);
      }
    }
  }
  return Mesh3D<FloatType, IndexType>{mesh_vtxs, cell_vtxs, cells_face_idxs};
}

template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> rect_cuboid(
    const Point<FloatType, 3>& corner_a,
    const Point<FloatType, 3>& corner_b,
    const Point<IndexType, 3>& n_divisions,
    bool tetra_elements = false) {
  datastructure::CrsMapUncompressed<IndexType> cell_indices;
  std::vector<Point<FloatType, 3>> vertices;
  std::vector<std::vector<IndexType>> cells_face_vtxs;

  // Calculate the step size in x and y direction
  const FloatType x_step = (corner_b[0] - corner_a[0]) / n_divisions[0];
  const FloatType y_step = (corner_b[1] - corner_a[1]) / n_divisions[1];
  const FloatType z_step = (corner_b[2] - corner_a[2]) / n_divisions[2];

  // Generate the vertices
  for (IndexType i = 0; i <= n_divisions[0]; ++i) {
    for (IndexType j = 0; j <= n_divisions[1]; ++j) {
      for (IndexType k = 0; k <= n_divisions[2]; ++k) {
        // Compute the x and y coordinates of the vertex
        const FloatType x = corner_a[0] + i * x_step;
        const FloatType y = corner_a[1] + j * y_step;
        const FloatType z = corner_a[2] + k * z_step;
        vertices.push_back({x, y, z});
      }
    }
  }
  // Generate the cell indices
  for (int i = 0; i < n_divisions[0]; ++i) {
    for (int j = 0; j < n_divisions[1]; ++j) {
      for (int k = 0; k < n_divisions[2]; ++k) {
        // Index of the bottom-front-left vertex of the cell
        const IndexType /*bottom_front_left  */ v0 =
            i * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            j * (n_divisions[2] + 1) + k;
        const IndexType /*bottom_front_right */ v1 =
            (i + 1) * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            j * (n_divisions[2] + 1) + k;
        const IndexType /*bottom_back_right  */ v2 =
            (i + 1) * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            j * (n_divisions[2] + 1) + (k + 1);
        const IndexType /*bottom_back_left   */ v3 =
            i * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            j * (n_divisions[2] + 1) + (k + 1);
        const IndexType /*top_front_left     */ v4 =
            i * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            (j + 1) * (n_divisions[2] + 1) + k;
        const IndexType /*top_front_right    */ v5 =
            (i + 1) * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            (j + 1) * (n_divisions[2] + 1) + k;
        const IndexType /*top_back_right     */ v6 =
            (i + 1) * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            (j + 1) * (n_divisions[2] + 1) + (k + 1);
        const IndexType /*top_back_left      */ v7 =
            i * (n_divisions[1] + 1) * (n_divisions[2] + 1) +
            (j + 1) * (n_divisions[2] + 1) + (k + 1);

        if (tetra_elements) {
          cell_indices.push_back({v0, v1, v5, v6});
          cells_face_vtxs.push_back(
              {3, v0, v5, v1, 3, v0, v1, v6, 3, v0, v6, v5, 3, v1, v5, v6});
          cell_indices.push_back({v0, v5, v4, v6});
          cells_face_vtxs.push_back(
              {3, v0, v4, v5, 3, v0, v5, v6, 3, v0, v6, v4, 3, v5, v4, v6});
          cell_indices.push_back({v0, v1, v2, v6});
          cells_face_vtxs.push_back(
              {3, v0, v1, v2, 3, v0, v6, v1, 3, v0, v2, v6, 3, v1, v6, v2});
          cell_indices.push_back({v0, v3, v2, v6});
          cells_face_vtxs.push_back(
              {3, v0, v2, v3, 3, v0, v3, v6, 3, v0, v6, v2, 3, v3, v2, v6});
          cell_indices.push_back({v0, v3, v7, v6});
          cells_face_vtxs.push_back(
              {3, v0, v3, v7, 3, v0, v6, v3, 3, v0, v7, v6, 3, v3, v6, v7});
          cell_indices.push_back({v0, v4, v7, v6});
          cells_face_vtxs.push_back(
              {3, v0, v7, v4, 3, v0, v4, v6, 3, v0, v6, v7, 3, v4, v7, v6});

        } else {
          // Store the cell as eight vertex indices (defining a hexahedron)
          cell_indices.push_back({v0, v1, v2, v3, v4, v5, v6, v7});
          cells_face_vtxs.push_back({4, v0, v4, v5, v1,    // Front
                                     4, v2, v6, v7, v3,    // Back
                                     4, v3, v7, v4, v0,    // Left
                                     4, v1, v5, v6, v2,    // Right
                                     4, v1, v2, v3, v0,    // Bottom
                                     4, v4, v7, v6, v5});  // Top
        }
      }
    }
  }

  auto mesh =
      Mesh3D<FloatType, IndexType>{vertices, cell_indices, cells_face_vtxs};
  return mesh;
}

}  // namespace mesh3d

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MESH_MESH_3D_HPP_
