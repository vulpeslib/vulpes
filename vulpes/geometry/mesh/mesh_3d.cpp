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
// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

#include "vulpes/geometry/mesh/mesh_3d.hpp"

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

#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkIdList.h>
#include <vtkNew.h>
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
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
void Mesh3D<FloatType, IndexType>::buildFacetToCellAndFacetToVertex(
    const CellsFaceVtxsUncompressed& cells_face_vtxs) {
  // the three vtxs in the face with smallest id, define uniquely a face
  constexpr IndexType UNDEF = static_cast<IndexType>(-1);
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
      const auto face_begin = face_vtxs.begin() + count;
      std::partial_sort(face_begin, face_begin + 3, face_begin + face_size);
      const auto face_key =
          FaceKey{face_vtxs[count], face_vtxs[count + 1], face_vtxs[count + 2]};
      const auto [it, inserted] =
          unique_faces.emplace(face_key, this->m_facet_to_cell.size());
      const auto face_id = it->second;
      //
      if (face_id >= (IndexType)this->m_facet_to_cell.size()) {
        this->m_facet_to_cell.resize(face_id + 1, {UNDEF, UNDEF});
      }
      auto& facet_cells = this->m_facet_to_cell[face_id];
      if (facet_cells[0] == UNDEF) {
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
  std::map<EdgeVtxs, IndexType> vtx_to_edge;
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
        const auto v_start =
            this->m_vtx_to_cell[vmin].size() > this->m_vtx_to_cell[vmax].size()
                ? vmax
                : vmin;
        for (const auto cell_id : this->m_vtx_to_cell[v_start]) {
          bool found = false;
          for (const auto other_face : this->m_cell_to_facet[cell_id]) {
            const auto facet_to_vtx_view = this->m_facet_to_vtx[other_face];
            const auto n_vxts = facet_to_vtx_view.size();
            for (IndexType j = 0; j < n_vxts; ++j) {
              const auto vtx_id = facet_to_vtx_view[j];
              const auto vtx_prev =
                  facet_to_vtx_view[(j + n_vxts - 1) % n_vxts];
              const auto vtx_next =
                  facet_to_vtx_view[(j + n_vxts + 1) % n_vxts];
              if ((vtx_id == v1) && ((vtx_prev == v2) || (vtx_next == v2))) {
                cell_to_edge.getRow(cell_id).push_back(edge_id);
                found = true;
                break;
              }
            }
            if (found) {
              break;
            }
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
    for (const auto eid : m_cell_to_edge[cell_id]) {
      edge_to_cell.getRow(eid).push_back(cell_id);
    }
  }
  m_edge_to_cell = edge_to_cell.template compress<IndexType>();
}

template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> Mesh3D<FloatType, IndexType>::extrude(
    const Mesh2D<FloatType, IndexType>& mesh_2d,
    const Eigen::Vector<FloatType, 2> z_range,
    IndexType n_elems) {
  assert(n_elems > 0);
  Mesh3D mesh;
  const Eigen::Vector<FloatType, -1> zz =
      Eigen::Vector<FloatType, -1>::LinSpaced(
          n_elems + 1, z_range[0], z_range[1]);
  // 1. build vertexes
  for (IndexType k = 0; k < n_elems + 1; ++k) {
    for (const auto& pt_2d : mesh_2d.getVertexes()) {
      mesh.m_vertexes.push_back({pt_2d[0], pt_2d[1], zz[k]});
    }
  }
  // 2. build cell to vtx
  const auto n_cells_2d = mesh_2d.numCells();
  mesh.m_cell_to_vtx.indices().push_back(0);
  const auto n_vtxs_2d = mesh_2d.getVertexes().size();
  for (IndexType cell_id = 0; cell_id < n_cells_2d; ++cell_id) {
    for (IndexType k = 0; k < n_elems; ++k) {
      const auto cell_vtxs = mesh_2d.getCellToVtxMap()[cell_id];
      for (IndexType lvid = 0; lvid < cell_vtxs.size(); ++lvid) {
        const auto vid = cell_vtxs[lvid];
        mesh.m_cell_to_vtx.data().push_back(vid + n_vtxs_2d * k);
        mesh.m_cell_to_vtx.data().push_back(vid + n_vtxs_2d * (k + 1));
      }
      mesh.m_cell_to_vtx.indices().push_back(mesh.m_cell_to_vtx.data().size());
    }
  }
  // 3. build facet to cell & facet to vertex
  // 3.1 facets that in 2D are cells
  constexpr IndexType UNDEF = static_cast<IndexType>(-1);
  mesh.m_facet_to_vtx.indices().push_back(0);
  for (IndexType cell_id = 0; cell_id < n_cells_2d; ++cell_id) {
    // build facet to cell
    // first and last slice are the only one that belong to one cell
    mesh.m_facet_to_cell.push_back({UNDEF, cell_id * n_elems});
    for (IndexType k = 1; k < n_elems; ++k) {
      // the cell with smaller z is the one where the ccw is outer
      mesh.m_facet_to_cell.push_back(
          {cell_id * n_elems + k - 1, cell_id * n_elems + k});
    }
    mesh.m_facet_to_cell.push_back({(cell_id + 1) * n_elems - 1, UNDEF});
    // build facet to vertex, the same map of cell to vtx for mesh_2d
    const auto cell_vtxs = mesh_2d.getCellToVtxMap()[cell_id];
    const auto n_cell_vtxs = cell_vtxs.size();
    for (IndexType k = 0; k < n_elems + 1; ++k) {
      for (IndexType lvid = 0; lvid < n_cell_vtxs; ++lvid) {
        const auto vid = cell_vtxs[lvid];
        mesh.m_facet_to_vtx.data().push_back(vid + n_vtxs_2d * k);
      }
      mesh.m_facet_to_vtx.indices().push_back(
          mesh.m_facet_to_vtx.indices().back() + n_cell_vtxs);
    }
  }
  // 3.2 facets that in 2D are edges (i.e. facets for the mesh_2d)
  const auto n_facets_2d =
      static_cast<IndexType>(mesh_2d.getFacetToCellMap().size());
  for (IndexType face_id = 0; face_id < n_facets_2d; ++face_id) {
    const auto facet_to_cell = mesh_2d.getFacetToCellMap()[face_id];
    // facet to cell, the same of 2d facet to cell but
    // repeated for each slice and reversed order to maintain ccw
    if (facet_to_cell[0] == UNDEF) {
      for (IndexType k = 0; k < n_elems; ++k) {
        mesh.m_facet_to_cell.push_back({UNDEF, facet_to_cell[1] * n_elems + k});
      }
    } else if (facet_to_cell[1] == UNDEF) {
      for (IndexType k = 0; k < n_elems; ++k) {
        mesh.m_facet_to_cell.push_back({facet_to_cell[0] * n_elems + k, UNDEF});
      }
    } else {
      for (IndexType k = 0; k < n_elems; ++k) {
        mesh.m_facet_to_cell.push_back(
            {facet_to_cell[0] * n_elems + k, facet_to_cell[1] * n_elems + k});
      }
    }
    // facet to vertex, each facet has 4 vtxs (side of the prism)
    const auto facet_to_vtx = mesh_2d.getFacetToVtxMap()[face_id];
    const std::array<IndexType, 2> edge_vtxs{facet_to_vtx[0], facet_to_vtx[1]};
    for (IndexType k = 0; k < n_elems; ++k) {
      mesh.m_facet_to_vtx.data().push_back(edge_vtxs[0] + k * n_vtxs_2d);
      mesh.m_facet_to_vtx.data().push_back(edge_vtxs[1] + k * n_vtxs_2d);
      mesh.m_facet_to_vtx.data().push_back(edge_vtxs[1] + (k + 1) * n_vtxs_2d);
      mesh.m_facet_to_vtx.data().push_back(edge_vtxs[0] + (k + 1) * n_vtxs_2d);
      mesh.m_facet_to_vtx.indices().push_back(
          mesh.m_facet_to_vtx.indices().back() + 4);
    }
  }
  // 4. build other maps
  mesh.buildInternalMaps();
  mesh.buildEdgeMaps();
  return mesh;
}

template class Mesh3D<double, int32_t>;
template class Mesh3D<double, uint32_t>;
template class Mesh3D<double, int64_t>;
template class Mesh3D<double, uint64_t>;

namespace mesh3d {
template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> readVTU(
    const std::string& filename, bool, bool add_tags) {
  using MeshType = Mesh3D<FloatType, IndexType>;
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

  // TODO: add check for unique vertexes

  // get cells
  datastructure::CrsMapUncompressed<IndexType> cell_vtxs;
  std::vector<std::vector<IndexType>> cells_face_idxs;
  const vtkIdType n_cells = unstructured_grid->GetNumberOfCells();
  for (vtkIdType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);

    // build cell vertexes
    vtkIdList* point_ids = cell->GetPointIds();
    for (vtkIdType j = 0; j < cell->GetNumberOfPoints(); ++j) {
      cell_vtxs.getRow(i).push_back(point_ids->GetId(j));
    }

    // build faces connectivity
    if (cell->GetCellType() == VTK_POLYHEDRON) {
      cells_face_idxs.emplace_back();
      auto& cell_faces = cells_face_idxs.back();
      const vtkIdType n_faces = cell->GetNumberOfFaces();
      const vtkIdType* face_vtxs_stream = cell->GetFaces();
      assert(face_vtxs_stream[0] == n_faces);
      size_t ptr = 1;
      for (vtkIdType k = 0; k < n_faces; ++k) {
        const vtkIdType n_face_vtxs = face_vtxs_stream[ptr++];
        cell_faces.push_back(n_face_vtxs);
        for (vtkIdType j = 0; j < n_face_vtxs; ++j) {
          const vtkIdType vtx_id = face_vtxs_stream[ptr++];
          cell_faces.push_back(vtx_id);
        }
      }
    } else if (cell->GetCellType() == VTK_TETRA) {
      // The VTK tetrahedron is defined by the four points (0-3); where (0,1,2)
      // is the base of the tetrahedron which, using the right hand rule, forms
      // a triangle whose normal points in the direction of the fourth point.
      const auto& vtxs = cell_vtxs.getRow(i);
      cells_face_idxs.push_back({
          3,
          vtxs[0],
          vtxs[2],
          vtxs[1],
          3,
          vtxs[1],
          vtxs[2],
          vtxs[3],
          3,
          vtxs[0],
          vtxs[3],
          vtxs[2],
          3,
          vtxs[0],
          vtxs[1],
          vtxs[3],
      });
    } else {
      assert(false && "NotImplemented");
      std::cout << "ERROR: Unhandled VTK CellType" << std::endl;
    }
  }

  // TODO: handle metadata

  if (add_tags) {
    // Get cell's tags
    const auto cells_data = unstructured_grid->GetCellData();
    const IndexType n_cells_arrays =
        static_cast<IndexType>(cells_data->GetNumberOfArrays());

    MeshTag<3, IndexType> mesh_tag;
    for (IndexType i = 0; i < n_cells_arrays; i++) {
      const std::string tag_name = cells_data->GetArrayName(i);
      assert(cells_data->GetArray(i)->GetNumberOfComponents() == 1);
      const auto cur_array_ptr = cells_data->GetArray(i);
      const IndexType n_elems =
          static_cast<IndexType>(cur_array_ptr->GetNumberOfTuples());
      for (IndexType j = 0; j < n_elems; j++) {
        const IndexType first_elem =
          static_cast<IndexType>(cur_array_ptr->GetTuple(j)[0]);
        mesh_tag.tags[MeshType::CellEnty][tag_name].push_back(first_elem);
      }
    }

    // Get point data to put in tags
    const auto points_data = unstructured_grid->GetPointData();

    const IndexType n_points_arrays =
        static_cast<IndexType>(points_data->GetNumberOfArrays());    
    for (IndexType i = 0; i < n_points_arrays; i++) {
      const std::string tag_name = points_data->GetArrayName(i);
      assert(points_data->GetArray(i)->GetNumberOfComponents() == 1);
      const auto cur_array_ptr = points_data->GetArray(i);
      const IndexType n_elems =
          static_cast<IndexType>(cur_array_ptr->GetNumberOfTuples());
      for (IndexType j = 0; j < n_elems; j++) {
        const IndexType first_elem =
            static_cast<IndexType>(cur_array_ptr->GetTuple(j)[0]);
        mesh_tag.tags[MeshType::VtxEnty][tag_name].push_back(first_elem);
      }
    }

    return Mesh3D<FloatType, IndexType>{
        mesh_vtxs, cell_vtxs, cells_face_idxs, mesh_tag};
  } else {
    return Mesh3D<FloatType, IndexType>{mesh_vtxs, cell_vtxs, cells_face_idxs};
  }
}

template <typename FloatType, typename IndexType>
Mesh3D<FloatType, IndexType> rect_cuboid(
    const Point<FloatType, 3>& corner_a,
    const Point<FloatType, 3>& corner_b,
    const Point<IndexType, 3>& n_divisions,
    bool tetra_elements) {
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

template Mesh3D<double, int32_t> readVTU<double, int32_t>(
    const std::string&, bool, bool);
template Mesh3D<double, uint32_t> readVTU<double, uint32_t>(
    const std::string&, bool, bool);
template Mesh3D<double, int64_t> readVTU<double, int64_t>(
    const std::string&, bool, bool);
template Mesh3D<double, uint64_t> readVTU<double, uint64_t>(
    const std::string&, bool, bool);

template Mesh3D<double, int32_t> rect_cuboid<double, int32_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<int32_t, 3>&,
    bool);
template Mesh3D<double, uint32_t> rect_cuboid<double, uint32_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<uint32_t, 3>&,
    bool);
template Mesh3D<double, int64_t> rect_cuboid<double, int64_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<int64_t, 3>&,
    bool);
template Mesh3D<double, uint64_t> rect_cuboid<double, uint64_t>(
    const Point<double, 3>&,
    const Point<double, 3>&,
    const Point<uint64_t, 3>&,
    bool);

}  // namespace mesh3d

}  // namespace geometry
}  // namespace vulpes
