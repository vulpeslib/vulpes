// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#ifndef VULPES_GEOMETRY_MESH_HPP_
#define VULPES_GEOMETRY_MESH_HPP_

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

#include <Eigen/Dense>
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

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/datastructure/kdtree.hpp"
#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

enum DataMode : std::uint8_t {
  Ascii = vtkXMLWriterBase::Ascii,
  Binary = vtkXMLWriterBase::Binary,
  Base64 = vtkXMLWriterBase::Appended
};

struct VtuOptions {
  vtkXMLWriterBase::CompressorType compressor_type =
      vtkXMLWriterBase::CompressorType::ZLIB;
  DataMode data_mode = DataMode::Base64;
};

template <typename FloatType, typename IndexType, IndexType OuterDim,
          IndexType SelfDim, typename Derived>
class MeshBase {
  static_assert(SelfDim > 0 && SelfDim <= 3);
  static_assert(OuterDim > 0 && OuterDim <= 3);

 public:
  static constexpr IndexType outer_dim = OuterDim;
  static constexpr IndexType self_dim = SelfDim;
  static constexpr IndexType vtx_per_face = self_dim <= 2 ? self_dim : -1;
  static constexpr bool is_manifold = !(outer_dim == self_dim);
  using index_t = IndexType;
  using SelfPoint = Point<FloatType, SelfDim>;
  using DualMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToFacetMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using FacetToCellMap =
      std::conditional_t<is_manifold,
                         datastructure::CrsMap<IndexType, IndexType>,
                         std::vector<std::array<IndexType, 2>>>;

  using FacetToVtxMap =
      datastructure::CrsMap<IndexType, IndexType, vtx_per_face>;
  using VtxToCellMap = datastructure::CrsMap<IndexType, IndexType>;

  std::vector<SelfPoint>& getVertexes() { return m_vertexes; }
  const std::vector<SelfPoint>& getVertexes() const { return m_vertexes; }

  DualMap& getDualMap() { return m_dual_graph; }
  const DualMap& getDualMap() const { return m_dual_graph; }

  CellToFacetMap& getCellToFacetMap() { return m_cell_to_facet; }
  const CellToFacetMap& getCellToFacetMap() const { return m_cell_to_facet; }

  CellToVtxMap& getCellToVtxMap() { return m_cell_to_vtx; }
  const CellToVtxMap& getCellToVtxMap() const { return m_cell_to_vtx; }

  FacetToCellMap& getFacetToCellMap() { return m_facet_to_cell; }
  const FacetToCellMap& getFacetToCellMap() const { return m_facet_to_cell; }

  FacetToVtxMap& getFacetToVtxMap() { return m_facet_to_vtx; }
  const FacetToVtxMap& getFacetToVtxMap() const { return m_facet_to_vtx; }

  VtxToCellMap& getVtxToCellMap() { return m_vtx_to_cell; }
  const VtxToCellMap& getVtxToCellMap() const { return m_vtx_to_cell; }

  IndexType numCells() const {
    assert(m_cell_to_facet.size() == m_dual_graph.size());
    assert(m_cell_to_facet.size() == m_cell_to_vtx.size());
    return m_cell_to_facet.size();
  }

  void buildInternalMaps() {
    buildVtxToCell();
    buildCellToFacet();
    buildDualGraph();
  }

  constexpr IndexType nEntity(std::size_t dim) const {
    return static_cast<const Derived*>(this)->nEntity(dim);
  }

  constexpr IndexType nLocEntity(std::size_t dim) const {
    return static_cast<const Derived*>(this)->nEntity(dim);
  }

  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    return static_cast<const Derived*>(this)->template getEntityToCellMap<dim>();
  }

  constexpr static inline bool parallel() { return false; }

 protected:
  // necessitates m_cell_to_vtx
  void buildVtxToCell() {
    datastructure::CrsMapUncompressed<IndexType> vtx_to_cell;
    for (IndexType cell_id = 0; cell_id < m_cell_to_vtx.size(); ++cell_id) {
      const IndexType n_vtxs = m_cell_to_vtx.getRow(cell_id).size();
      for (IndexType vtx_id = 0; vtx_id < n_vtxs; ++vtx_id) {
        vtx_to_cell.getRow(m_cell_to_vtx(cell_id, vtx_id)).push_back(cell_id);
      }
    }
    m_vtx_to_cell = vtx_to_cell.template compress<IndexType>();
  };

  // necessitates m_facet_to_cell
  void buildCellToFacet() {
    datastructure::CrsMapUncompressed<IndexType> cell_to_facet;
    const IndexType n_facets = m_facet_to_cell.size();
    for (IndexType facet_id = 0; facet_id < n_facets; ++facet_id) {
      for (const auto cell_id : m_facet_to_cell[facet_id]) {
        // if not on the boundary
        if (cell_id != -1) {
          cell_to_facet.getRow(cell_id).push_back(facet_id);
        }
      }
    }
    m_cell_to_facet = cell_to_facet.template compress<IndexType>();
  };

  // necessitates m_cell_to_facet and m_facet_to_cell
  void buildDualGraph() {
    datastructure::CrsMapUncompressed<IndexType> dual_graph;
    for (IndexType cell_id = 0; cell_id < m_cell_to_facet.size(); ++cell_id) {
      for (const auto facet_id : m_cell_to_facet.getRow(cell_id)) {
        for (const auto cell_neigh : m_facet_to_cell[facet_id]) {
          if (cell_neigh != -1 && cell_neigh != cell_id) {
            dual_graph.getRow(cell_id).push_back(cell_neigh);
          }
        }
      }
    }
    m_dual_graph = dual_graph.template compress<IndexType>();
  }

  std::vector<SelfPoint> m_vertexes;
  // strong dual graph (a facet must be in common)
  // the graph is stored as the list of neighbors for each vertex
  DualMap m_dual_graph;
  CellToFacetMap m_cell_to_facet;
  CellToVtxMap m_cell_to_vtx;
  FacetToCellMap m_facet_to_cell;
  // in 1D facets are isomophic to vertices
  FacetToVtxMap m_facet_to_vtx;
  VtxToCellMap m_vtx_to_cell;
};

template <typename FloatType, typename IndexType>
class Mesh2D : public MeshBase<FloatType, IndexType, 2, 2,
                               Mesh2D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 2>;
  // the two vertices id the identify an edge
  using EdgeToCellKey = std::array<IndexType, 2>;
  // the two cell ids to which the cell belongs
  // -1 if the edge belongs to one cell only (is on boundary)
  // first cell is the one where the edge is passed with increasing vertex id
  // last element is the edge id
  using EdgeToCellVal = std::array<IndexType, 3>;

  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;

  Mesh2D() {}

  explicit Mesh2D(const std::vector<SelfPoint>& vertexes,
                  const CellToVtxMapUncompressed& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildMesh();
  }

  explicit Mesh2D(const std::vector<SelfPoint>& vertexes,
                  const CellToVtxMap& cell_vertices) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices;
    buildMesh();
  }

  void outputVTU(const std::string& filename,
                 const VtuOptions& options = {}) const;

  constexpr IndexType nEntity(std::size_t dim) const {
    if (dim == 0) {
      return this->getVertexes().size();
    } else if (dim == 1) {
      return this->getFacetToCellMap().size();
    } else if (dim == 2) {
      assert(this->m_cell_to_facet.size() == this->m_dual_graph.size());
      return this->getDualMap().size();
    } else {
      assert(false);
    }
  }

  template <std::size_t dim>
  constexpr auto& getEntityToCellMap() const {
    if constexpr (dim == 0) {
      return this->getVtxToCellMap();
    } else if constexpr (dim == 1) {
      return this->getFacetToCellMap();
    } else {
      static_assert(dim * 0);
    }
  }

 protected:
  void buildMesh() {
    buildFacetToCellAndCellToFacetAndFacetToVertex();
    this->buildVtxToCell();
    this->buildDualGraph();
  }
  // map a pair of vertices (that identify a facet)
  // to a pair of cells (one if on boundary, identified as -1)
  // TODO: maybe an unordered map is slightly faster (if the hash is well done)
  std::map<EdgeToCellKey, EdgeToCellVal> m_edge_to_cell_map;
  // necessitates m_cell_to_vtx
  void buildFacetToCellAndCellToFacetAndFacetToVertex();
};

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::outputVTU(const std::string& filename,
                                             const VtuOptions& options) const {
  vtkNew<vtkUnstructuredGrid> unstructured_grid;

  // set vertices
  vtkNew<vtkPoints> points;
  for (const auto& point : this->m_vertexes) {
    points->InsertNextPoint(point[0], point[1], 0.0);
  }
  unstructured_grid->SetPoints(points);

  // set cells
  vtkNew<vtkCellArray> cells;
  for (IndexType cell_id = 0; cell_id < this->m_cell_to_vtx.size(); ++cell_id) {
    const auto cell = this->m_cell_to_vtx.getRow(cell_id);
    vtkNew<vtkPolygon> vtk_cell;
    vtk_cell->GetPointIds()->SetNumberOfIds(cell.size());
    for (IndexType i = 0; i < cell.size(); ++i) {
      vtk_cell->GetPointIds()->SetId(i, cell[i]);
    }
    cells->InsertNextCell(vtk_cell);
  }
  unstructured_grid->SetCells(VTK_POLYGON, cells);

  // save
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName(filename.c_str());
  writer->SetInputData(unstructured_grid);
  writer->SetCompressorType(options.compressor_type);
  writer->SetDataMode(options.data_mode);
  writer->Write();
}

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType,
            IndexType>::buildFacetToCellAndCellToFacetAndFacetToVertex() {
  datastructure::CrsMapUncompressed<IndexType> cell_to_facet;
  cell_to_facet.resize(this->m_cell_to_vtx.size());
  // compute the edge to cell map, each edge belong to two elements if
  // internal one if on the boundary
  for (IndexType cell_id = 0; cell_id < this->m_cell_to_vtx.size(); ++cell_id) {
    const auto cell = this->m_cell_to_vtx.getRow(cell_id);
    for (IndexType v_id = 0; v_id < cell.size(); ++v_id) {
      // vertex id of the points in the edge
      const IndexType edge_left = cell[v_id];
      const IndexType edge_right = cell[(v_id + 1) % cell.size()];
      // the vertex id in the edge must be increasing
      // moreover, the one with the "correct" orientation is in the first
      // place
      EdgeToCellVal edge_to_cell_val = {-1, -1, -1};
      std::size_t wrong_orientation = !(edge_left < edge_right);
      EdgeToCellKey edge_to_cell_key =
          wrong_orientation ? EdgeToCellKey{edge_right, edge_left}
                            : EdgeToCellKey{edge_left, edge_right};
      edge_to_cell_val[wrong_orientation] = cell_id;
      auto [it, inserted] =
          m_edge_to_cell_map.emplace(edge_to_cell_key, edge_to_cell_val);
      if (!inserted) {
        it->second[wrong_orientation] = cell_id;
      } else {
        it->second[2] = m_edge_to_cell_map.size() - 1;
      }
      cell_to_facet[cell_id].push_back(it->second[2]);
    }
  }
  // fill the data structures
  std::vector<IndexType> edge_vtx_data(m_edge_to_cell_map.size() * 2);
  this->m_facet_to_cell.resize(m_edge_to_cell_map.size());
  for (const auto& [edge_vtxs, cells] : m_edge_to_cell_map) {
    edge_vtx_data[2 * cells[2]] = edge_vtxs[0];
    edge_vtx_data[2 * cells[2] + 1] = edge_vtxs[1];
    this->m_facet_to_cell[cells[2]] = {cells[0], cells[1]};
  }
  using FacetToVtxMap = decltype(this->m_facet_to_vtx);
  this->m_facet_to_vtx = FacetToVtxMap(std::move(edge_vtx_data), {});
  this->m_cell_to_facet = cell_to_facet.template compress<IndexType>();
}

namespace internal {
inline std::string getFileExtension(const std::string& filename) {
  std::size_t dotPos = filename.find_last_of('.');

  if (dotPos == std::string::npos || dotPos == 0 ||
      dotPos == filename.length() - 1) {
    return "";
  }

  return filename.substr(dotPos + 1);
}

inline std::vector<std::array<double, 3>> readpts(const std::string& filename) {
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cerr << "Error: Could not open file " << filename << std::endl;
    return {};
  }

  std::vector<std::array<double, 3>> points;
  std::string line;
  bool readingPoints = false;
  int num_points = 0;

  while (std::getline(file, line)) {
    std::istringstream iss(line);
    if (line.find("POINTS") != std::string::npos) {
      std::string keyword;
      iss >> keyword;
      iss >> num_points;
      readingPoints = true;
      continue;
    }

    if (readingPoints) {
      std::array<double, 3> point;
      while (iss >> point[0] >> point[1] >> point[2]) {
        points.push_back(point);
      }
    }

    if (readingPoints && points.size() >= static_cast<size_t>(num_points)) {
      break;
    }
  }

  file.close();
  return points;
}
}  // namespace internal

namespace mesh2d {

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> read(const std::string& filename,
                                  bool check_vtxs_unique = true) {
  vtkSmartPointer<vtkPointSet> unstructured_grid;
  bool read_pts = false;
  // read file
  const auto ext = internal::getFileExtension(filename);
  if (ext == "vtu") {
    vtkNew<vtkXMLUnstructuredGridReader> reader;
    reader->SetFileName(filename.c_str());
    reader->Update();
    unstructured_grid = reader->GetOutput();
  } else if (ext == "vtk") {
    vtkNew<vtkPolyDataReader> reader;
    reader->SetFileName(filename.c_str());
    reader->Update();
    unstructured_grid = reader->GetOutput();
    static_assert(
        std::is_same_v<decltype(unstructured_grid->GetPoints()->GetPoint(0)),
                       double*>);
    read_pts = true;
  } else {
    assert(false && "File with not supported extension");
  }

  std::vector<std::array<double, 3>> precise_pts;
  if (read_pts) precise_pts = internal::readpts(filename);
  // get points
  std::vector<Point<FloatType, 2>> mesh_vtxs;
  vtkPoints* points = unstructured_grid->GetPoints();
  mesh_vtxs.resize(points->GetNumberOfPoints());
  for (vtkIdType i = 0; i < points->GetNumberOfPoints(); ++i) {
    const double* point = read_pts ? &precise_pts[i][0] : points->GetPoint(i);
    mesh_vtxs[i][0] = point[0];
    mesh_vtxs[i][1] = point[1];
    assert(point[2] == 0);
  }

  // TODO: should this become a method of mesh to check consistency?
  // TODO: implement query radius instead of looking for the 2 nearest
  if (check_vtxs_unique) {
    datastructure::KDTree<2> tree_vtx(&mesh_vtxs[0][0], mesh_vtxs.size() * 2);
    tree_vtx.build(16, true, true);
    // TODO: loop over each point
    // TODO: normalize distance by point magnitude
    // TODO: put 1e-14 as constant outside
    // TODO: add for 3D
    const auto [dists, indxs] = tree_vtx.queryKnn<2.0>(&mesh_vtxs[0][0], 1, 2);
    if (dists(1, 0) < 1e-14) {
      std::cout << "ERROR: Vertex collision" << std::endl;
      std::exit(-1);
    }
  }

  // get cells
  datastructure::CrsMapUncompressed<IndexType> mesh_cells;
  const vtkIdType n_cells = unstructured_grid->GetNumberOfCells();
  for (vtkIdType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);
    const int n_points = cell->GetNumberOfPoints();
    for (int j = 0; j < n_points; ++j) {
      mesh_cells.getRow(i).push_back(cell->GetPointId(j));
    }
  }

  return Mesh2D<FloatType, IndexType>{mesh_vtxs, mesh_cells};
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle(const Point<FloatType, 2>& corner_a,
                                       const Point<FloatType, 2>& corner_b,
                                       const Point<IndexType, 2>& n_divisions,
                                       bool tria_elements = false) {
  datastructure::CrsMapUncompressed<IndexType> cell_indices;
  std::vector<Point<FloatType, 2>> vertices;
  // Calculate the step size in x and y direction
  const FloatType x_step = (corner_b[0] - corner_a[0]) / n_divisions[0];
  const FloatType y_step = (corner_b[1] - corner_a[1]) / n_divisions[1];

  // Generate the vertices
  for (IndexType i = 0; i <= n_divisions[0]; ++i) {
    for (IndexType j = 0; j <= n_divisions[1]; ++j) {
      // Compute the x and y coordinates of the vertex
      const FloatType x = corner_a[0] + i * x_step;
      const FloatType y = corner_a[1] + j * y_step;
      vertices.push_back({x, y});
    }
  }

  // Generate the cell indices
  for (IndexType i = 0; i < n_divisions[0]; ++i) {
    for (IndexType j = 0; j < n_divisions[1]; ++j) {
      // Index of the bottom-left vertex of the cell
      const IndexType bottom_left = i * (n_divisions[1] + 1) + j;
      const IndexType bottom_right = (i + 1) * (n_divisions[1] + 1) + j;
      const IndexType top_left = i * (n_divisions[1] + 1) + (j + 1);
      const IndexType top_right = (i + 1) * (n_divisions[1] + 1) + (j + 1);
      // Store the cell as four vertex indices
      if (tria_elements) {
        cell_indices.push_back({bottom_left, bottom_right, top_left});
        cell_indices.push_back({bottom_right, top_right, top_left});
      } else {
        cell_indices.push_back(
            {bottom_left, bottom_right, top_right, top_left});
      }
    }
  }

  return Mesh2D<FloatType, IndexType>{vertices, cell_indices};
}

}  // namespace mesh2d

// TODO: specializations for fixes dimensions
// TODO: specialization for cartesian mesh

template <typename FloatType, typename IndexType>
class Mesh3D : public MeshBase<FloatType, IndexType, 3, 3,
                               Mesh3D<FloatType, IndexType>> {
 public:
  using SelfPoint = Point<FloatType, 3>;
  using CellToVtxMap = datastructure::CrsMap<IndexType, IndexType>;
  using CellToVtxMapUncompressed = datastructure::CrsMapUncompressed<IndexType>;
  // for each cell a vector with the vertex indices of each face of that cell
  // (like in VTU and voro++)
  using CellsFaceVtxsUncompressed = std::vector<std::vector<IndexType>>;
  using EdgeVtxs = std::array<IndexType, 2>;
  using EdgeToVertexMap = std::vector<EdgeVtxs>;
  using CellToEdgeMap = datastructure::CrsMap<IndexType, IndexType>;
  using EdgeToCellMap = datastructure::CrsMap<IndexType, IndexType>;

  explicit Mesh3D(const std::vector<SelfPoint>& vertexes,
                  const CellToVtxMapUncompressed& cell_vertices,
                  const CellsFaceVtxsUncompressed& cells_face_vtxs) {
    this->m_vertexes = vertexes;
    this->m_cell_to_vtx = cell_vertices.template compress<IndexType>();
    buildFacetToCellAndFacetToVertex(cells_face_vtxs);
    this->buildInternalMaps();
    buildEdgeMaps();
  }

  EdgeToVertexMap& getEdgeToVertexMap() { return m_edge_to_vtx; }
  const EdgeToVertexMap& getEdgeToVertexMap() const { return m_edge_to_vtx; }

  CellToEdgeMap& getCellToEdgeMap() { return m_cell_to_edge; }
  const CellToEdgeMap& getCellToEdgeMap() const { return m_cell_to_edge; }

  EdgeToCellMap& getEdgeToCellMap() { return m_edge_to_cell; }
  const EdgeToCellMap& getEdgeToCellMap() const { return m_edge_to_cell; }

  void outputVTU(const std::string& filename,
                 const VtuOptions& options = {}) const;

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
  EdgeToVertexMap m_edge_to_vtx;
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
    size_t next_face_size_idx = 0;
    size_t face_size = -1;
    while (count < face_vtxs.size()) {
      //
      face_size = face_vtxs[count];
      next_face_size_idx += face_size + 1;
      count++;
      //
      assert(count + face_size <= face_vtxs.size());
      std::partial_sort(&face_vtxs[count], &face_vtxs[count + 3],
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

  std::unordered_map<EdgeVtxs, IndexType,
                     decltype([](const auto& key) { return key[0]; })>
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
void Mesh3D<FloatType, IndexType>::outputVTU(const std::string& filename,
                                             const VtuOptions& options) const {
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
    unstructured_grid->InsertNextCell(VTK_POLYHEDRON, cell.size(),
                                      vtk_vtx_ids.data(), n_faces,
                                      faces->GetPointer(0));
  }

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
Mesh3D<FloatType, IndexType> readVTU(const std::string& filename,
                                     bool check_vtxs_unique = true) {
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
    vtkIdType* face_vtxs_stream = cell->GetFaces();
    assert(face_vtxs_stream[0] == n_faces);
    size_t ptr = 1;
    for (vtkIdType i = 0; i < n_faces; ++i) {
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
Mesh3D<FloatType, IndexType> rect_cuboid(const Point<FloatType, 3>& corner_a,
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
              {3, v0, v1, v5, 3, v0, v1, v6, 3, v0, v5, v6, 3, v1, v5, v6});
          cell_indices.push_back({v0, v5, v4, v6});
          cells_face_vtxs.push_back(
              {3, v0, v5, v4, 3, v0, v5, v6, 3, v0, v4, v6, 3, v5, v4, v6});
          cell_indices.push_back({v0, v1, v2, v6});
          cells_face_vtxs.push_back(
              {3, v0, v1, v2, 3, v0, v1, v6, 3, v0, v2, v6, 3, v1, v2, v6});
          cell_indices.push_back({v0, v3, v2, v6});
          cells_face_vtxs.push_back(
              {3, v0, v3, v2, 3, v0, v3, v6, 3, v0, v2, v6, 3, v3, v2, v6});
          cell_indices.push_back({v0, v3, v7, v6});
          cells_face_vtxs.push_back(
              {3, v0, v3, v7, 3, v0, v3, v6, 3, v0, v7, v6, 3, v3, v7, v6});
          cell_indices.push_back({v0, v4, v7, v6});
          cells_face_vtxs.push_back(
              {3, v0, v4, v7, 3, v0, v4, v6, 3, v0, v7, v6, 3, v4, v7, v6});

        } else {
          // Store the cell as eight vertex indices (defining a hexahedron)
          cell_indices.push_back({v0, v1, v2, v3, v4, v5, v6, v7});
          cells_face_vtxs.push_back({4, v0, v1, v5, v4,    // Front
                                     4, v3, v2, v6, v7,    // Back
                                     4, v0, v3, v7, v4,    // Left
                                     4, v1, v2, v6, v5,    // Right
                                     4, v0, v1, v2, v3,    // Bottom
                                     4, v4, v5, v6, v7});  // Top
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

#endif  // VULPES_GEOMETRY_MESH_HPP_
