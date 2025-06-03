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

#include "vulpes/geometry/mesh/mesh_2d.hpp"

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
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::fixVertexAndFacetsOrders() {
#ifdef AGG_BOOST_TABLE
  for (IndexType cid = 0; cid < this->m_cell_to_facet.size(); ++cid) {
    boost::unordered_flat_map<IndexType, std::array<IndexType, IndexType>>
        edges_as_vtx_pairs;
    for (const auto fid : this->m_cell_to_facet[cid]) {
      // check the edge orientation
      if (this->m_facet_to_cell[fid][0] == cid) {
        edges_as_vtx_pairs[this->m_facet_to_vtx[fid][0]] = {
            this->m_facet_to_vtx[fid][1], fid};
      } else {
        edges_as_vtx_pairs[this->m_facet_to_vtx[fid][1]] = {
            this->m_facet_to_vtx[fid][0], fid};
      }
    }

    auto curr_cell_vtxs = &this->m_cell_to_vtx[cid][0];
    auto curr_cell_facets = &this->m_cell_to_facet[cid][0];
    curr_cell_vtxs[0] = edges_as_vtx_pairs.begin()->first;
    curr_cell_facets[0] = edges_as_vtx_pairs.begin()->second[1];
    for (IndexType i = 1; i < edges_as_vtx_pairs.size(); ++i) {
      const auto next = edges_as_vtx_pairs[curr_cell_vtxs[i - 1]];
      curr_cell_vtxs[i] = next[0];
      curr_cell_facets[i] = next[1];
    }
  }
#else
  for (IndexType cid = 0; cid < this->m_cell_to_facet.size(); ++cid) {
    std::vector<std::array<IndexType, 3>> edges_as_vtx_pairs;
    for (const auto fid : this->m_cell_to_facet[cid]) {
      // check the edge orientation
      if (this->m_facet_to_cell[fid][0] == cid) {
        edges_as_vtx_pairs.push_back(
            {this->m_facet_to_vtx[fid][0], this->m_facet_to_vtx[fid][1], fid});
      } else {
        edges_as_vtx_pairs.push_back(
            {this->m_facet_to_vtx[fid][1], this->m_facet_to_vtx[fid][0], fid});
      }
    }

    auto curr_cell_vtxs = &this->m_cell_to_vtx[cid][0];
    auto curr_cell_facets = &this->m_cell_to_facet[cid][0];
    curr_cell_vtxs[0] = edges_as_vtx_pairs[0][0];
    curr_cell_facets[0] = edges_as_vtx_pairs[0][2];
    for (std::size_t i = 1; i < edges_as_vtx_pairs.size(); ++i) {
      std::array<IndexType, 3> next;
      for (std::size_t j = 0; j < edges_as_vtx_pairs.size(); ++j) {
        if (edges_as_vtx_pairs[j][0] == curr_cell_vtxs[i - 1]) {
          next = edges_as_vtx_pairs[j];
          break;
        }
      }
      curr_cell_vtxs[i] = next[1];
      curr_cell_facets[i] = next[2];
    }
  }
#endif
}

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::
    buildFacetToCellAndCellToFacetAndFacetToVertex() {
  // the two vertices id the identify an edge
  using EdgeToCellKey = std::array<IndexType, 2>;
  // the two cell ids to which the cell belongs
  // -1 if the edge belongs to one cell only (is on boundary)
  // first cell is the one where the edge is passed with increasing vertex id
  // last element is the edge id
  using EdgeToCellVal = std::array<IndexType, 3>;
  datastructure::CrsMapUncompressed<IndexType> cell_to_facet;
  std::map<EdgeToCellKey, EdgeToCellVal> edge_to_cell_map;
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
      EdgeToCellVal edge_to_cell_val = {
          static_cast<IndexType>(-1), static_cast<IndexType>(-1),
          static_cast<IndexType>(-1)};
      const std::size_t wrong_orientation = !(edge_left < edge_right);
      EdgeToCellKey edge_to_cell_key =
          wrong_orientation ? EdgeToCellKey{edge_right, edge_left}
                            : EdgeToCellKey{edge_left, edge_right};
      edge_to_cell_val[wrong_orientation] = cell_id;
      auto [it, inserted] =
          edge_to_cell_map.emplace(edge_to_cell_key, edge_to_cell_val);
      if (!inserted) {
        assert(it->second[wrong_orientation] == static_cast<IndexType>(-1));
        it->second[wrong_orientation] = cell_id;
      } else {
        it->second[2] = edge_to_cell_map.size() - 1;
      }
      cell_to_facet[cell_id].push_back(it->second[2]);
    }
  }
  // fill the data structures
  std::vector<IndexType> edge_vtx_data(edge_to_cell_map.size() * 2);
  this->m_facet_to_cell.resize(edge_to_cell_map.size());
  for (const auto& [edge_vtxs, cells] : edge_to_cell_map) {
    edge_vtx_data[2 * cells[2]] = edge_vtxs[0];
    edge_vtx_data[2 * cells[2] + 1] = edge_vtxs[1];
    this->m_facet_to_cell[cells[2]] = {cells[0], cells[1]};
  }
  using FacetToVtxMap = decltype(this->m_facet_to_vtx);
  this->m_facet_to_vtx = FacetToVtxMap(std::move(edge_vtx_data), {});
  this->m_cell_to_facet = cell_to_facet.template compress<IndexType>();
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType>
Mesh2D<FloatType, IndexType>::intersectCartesianGrid(
    IndexType n_cells_x, FloatType stretch) const {
  // 1. create grid object
  constexpr auto MAX = std::numeric_limits<FloatType>::max();
  SelfPoint min_corner = SelfPoint::Ones() * MAX;
  SelfPoint max_corner = -SelfPoint::Ones() * MAX;
  for (const auto& point : this->m_vertexes) {
    min_corner = min_corner.cwiseMin(point);
    max_corner = max_corner.cwiseMax(point);
  }
  // avoid exact match of cartesian grid with mesh by adding little extra space
  constexpr auto DELTA = 1.0 + 10.0 * std::numeric_limits<FloatType>::epsilon();
  min_corner(0) *= min_corner(0) > 0.0 ? 1 / DELTA : DELTA;
  max_corner(0) *= max_corner(0) > 0.0 ? DELTA : 1 / DELTA;
  using Vectord = Eigen::Vector<FloatType, -1>;
  const Vectord x_grid =
      Vectord::LinSpaced(n_cells_x + 1, min_corner(0), max_corner(0));
  std::array<FloatType, 2> h = {(max_corner(0) - min_corner(0)) / n_cells_x, 0};
  h[1] = h[0] * stretch;
  std::array<std::vector<FloatType>, 2> grids = {
      std::vector<FloatType>{min_corner[0]},
      std::vector<FloatType>{min_corner[1]}};
  for (std::size_t d = 0; d < 2; ++d) {
    std::size_t i = 1;
    do {
      grids[d].push_back(grids[d][0] + i * h[d]);
      i++;
    } while (grids[d].back() < max_corner(d));
  }
  // 2. intersect all segments with boundary (polygon)
  //    find which cells on bnd
  using CellIntersectStatusType = int8_t;
  enum CellIntersectStatus : CellIntersectStatusType {
    BND = 0,
    INTERNAL = 1,
    EXTERNAL = 2
  };
  using CartesianCellIntersect = Eigen::Matrix<CellIntersectStatusType, -1, -1>;
  const auto cart_rows = grids[0].size() - 1;
  const auto cart_cols = grids[1].size() - 1;
  CartesianCellIntersect cartesian_cell_intersect =
      CartesianCellIntersect::Constant(cart_rows, cart_cols, EXTERNAL);
  constexpr IndexType UNDEF = static_cast<IndexType>(-1);
  datastructure::CrsMapUncompressed<IndexType> cart_cell_to_facet_uncpr;
  cart_cell_to_facet_uncpr.resize(cartesian_cell_intersect.size());
  for (IndexType fid = 0; fid < this->m_facet_to_cell.size(); ++fid) {
    // if not boundary (i.e. facet belongs to 2 cells), skip
    if ((this->m_facet_to_cell[fid][0] != UNDEF) &&
        (this->m_facet_to_cell[fid][1] != UNDEF)) {
      continue;
    }
    // Amanatides & Woo algorithm
    // https://github.com/cgyurgyik/fast-voxel-traversal-algorithm/blob/master/overview/FastVoxelTraversalOverview.md
    const auto vtx1 = this->m_vertexes[this->m_facet_to_vtx[fid][0]];
    const auto vtx2 = this->m_vertexes[this->m_facet_to_vtx[fid][1]];

    Eigen::Vector<int64_t, 2> start_idx, end_idx, step;
    Point<FloatType, 2> t_max, t_delta;
    Point<FloatType, 2> direction = vtx2 - vtx1;

    // Compute start and end indices, step, t_delta and t_max for each axis
    for (std::size_t d = 0; d < 2; ++d) {
      const auto it0 =
          std::upper_bound(grids[d].begin(), grids[d].end(), vtx1[d]);
      assert(it0 > grids[d].begin());
      const auto it1 =
          std::upper_bound(grids[d].begin(), grids[d].end(), vtx2[d]);
      assert(it1 > grids[d].begin());
      start_idx[d] = std::distance(grids[d].begin(), it0) - 1;
      end_idx[d] = std::distance(grids[d].begin(), it1) - 1;

      step[d] = (direction[d] > 0) ? 1 : -1;

      const FloatType cell_start = grids[d][start_idx[d]];
      const FloatType cell_end = grids[d][start_idx[d] + step[d]];
      const FloatType dist_to_boundary =
          (step[d] > 0) ? cell_end - vtx1[d] : vtx1[d] - cell_start;

      t_delta[d] = (direction[d] != 0)
                       ? std::abs((cell_end - cell_start) / direction[d])
                       : std::numeric_limits<FloatType>::infinity();
      t_max[d] = (direction[d] != 0)
                     ? dist_to_boundary / std::abs(direction[d])
                     : std::numeric_limits<FloatType>::infinity();
    }

    Eigen::Vector<int64_t, 2> cell = start_idx;
    while (true) {
      cartesian_cell_intersect(cell[0], cell[1]) = BND;
      cart_cell_to_facet_uncpr[i + j * cart_rows].push_back(fid);
      if (cell == end_idx) {
        break;
      }
      const int64_t d = (t_max[0] < t_max[1]) ? 0 : 1;
      cell[d] += step[d];
      t_max[d] += t_delta[d];
    }
  }
  const auto cart_cell_to_facet =
      cart_cell_to_facet_uncpr.template compress<IndexType>();
  // 3. find all internal cells
  // WARNING: we suppose that a cell is internal if there is at least
  // a vertex inside it. This assumption is reasonable only if the
  // cartesian grid is much more coarse that the original grid
  for (const auto& vtx : this->m_vertexes) {
    std::array<std::size_t, 2> cart_id;
    for (std::size_t d = 0; d < 2; ++d) {
      const auto it =
          std::upper_bound(grids[d].begin(), grids[d].end(), vtx[d]);
      cart_id[d] = std::distance(grids[d].begin(), it);
      assert(cart_id[d] > 0);
      cart_id[d]--;
      if (*it == vtx[d] && (grids[d].begin() != it)) {
        std::cout << "WARNING: Point in landing exactly on cartesian grid"
                  << std::endl;
      }
    }
    if (cartesian_cell_intersect(cart_id[0], cart_id[1]) == EXTERNAL) {
      cartesian_cell_intersect(cart_id[0], cart_id[1]) = INTERNAL;
    }
  }

  // tmp. export cartesian mesh
  const auto mesh = mesh2d::rectangle<FloatType, IndexType>(
      {grids[0][0], grids[1][0]}, {grids[0].back(), grids[1].back()},
      {grids[0].size() - 1, grids[1].size() - 1});

  std::vector<double> cell_intersect_status_vec;
  for (Eigen::Index i = 0; i < cartesian_cell_intersect.rows(); ++i) {
    for (Eigen::Index j = 0; j < cartesian_cell_intersect.cols(); ++j) {
      cell_intersect_status_vec.push_back(cartesian_cell_intersect(i, j));
    }
  }
  MeshExporter exporter(mesh);
  typename decltype(exporter)::MeshDataAttachement data;
  data.cell_data["CellInsertectStatus"] = cell_intersect_status_vec;
  exporter.setData(data);
  exporter.save("cartesian.vtu");

  std::vector<SelfPoint> new_vtxs;
  datastructure::CrsMapUncompressed<IndexType, 8> new_cell_to_vtxs;
  // TODO: fill this datastructures above

  // 4. clip bnd cells
  using EdgeIntersection = std::array<IndexType, 2>;
  // map two edges (fine, cartesian) to the id of the vertex they intersect
  std::map<EdgeIntersection, IndexType> edges_intersections;
  // for each cartesia cell
  for (Eigen::Index i = 0; i < cartesian_cell_intersect.rows(); ++i) {
    for (Eigen::Index j = 0; j < cartesian_cell_intersect.cols(); ++j) {
      if (cartesian_cell_intersect(i, j) != BND) {
        continue;
      }
      const auto cart_cell_id = i + j * cart_rows;
      const auto fine_facets = cart_cell_to_facet[cart_cell_id];
      std::vector<bool> visited(fine_facets.size(), false);
      const auto cart_facets = mesh.getCellToFacetMap()[cart_cell_id];
      IndexType intersected_facets = 0;
      while (intersected_facets < facets.size()) {
        using IntersectType = decltype(edges_intersections)::iterator;
        std::vector<IntersectType> intersects;
        // find starting point
        for (auto fit = fine_facets.begin(); fit != fine_facets.end(); ++fit) {
          if (visited[std::distance(fine_facets.begin(), it)]) {
            continue;
          }
          for (std::size_t cfid = 0; cfid < 4; ++cfid) {
            if () {
              const auto [edge_intersection_it, inserted] =
                  edges_intersections.emplace({*fit, cfid}, new_vtxs.size());
              if (inserted) {
                new_vtxs.push_back(intersect_vtx);
              }
              intersects.push_back(edge_intersection_it);
            }
          }
          if (intersects.size() > 0) {
            break;
          }
        }
        if (intersects.size() == 2) {
          // compute cell
        } else {
          assert(intersects.size() == 1)
          // compute intersection
          // follow lead
          // compute intersection
          // compute cell
        }
      }
    }
  }

  // 5. merge cells
  return {};
}

template class Mesh2D<double, int32_t>;
template class Mesh2D<double, uint32_t>;
template class Mesh2D<double, int64_t>;
template class Mesh2D<double, uint64_t>;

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
      std::array<double, 3> point = {};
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
Mesh2D<FloatType, IndexType> read(
    const std::string& filename, bool check_vtxs_unique) {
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
        std::is_same_v<
            decltype(unstructured_grid->GetPoints()->GetPoint(0)), double*>);
    read_pts = true;
  } else {
    assert(false && "File with not supported extension");
  }

  std::vector<std::array<double, 3>> precise_pts;
  if (read_pts) {
    precise_pts = internal::readpts(filename);
  }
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
    // TODO: put 1e-14 as constant outside
    // TODO: add for 3D
    for (std::size_t vid = 0; vid < mesh_vtxs.size(); ++vid) {
      const auto& vtx = mesh_vtxs[vid];
      const auto [dists, indxs] = tree_vtx.queryKnn<2.0>(vtx.data(), 1, 2);
      if (dists(1, 0) < 1e-8) {
        std::cout << "ERROR: Vertex collision between vertex " << vid
                  << " and vertex " << indxs(1, 0) << " with coordinates "
                  << vtx.transpose() << " and "
                  << mesh_vtxs[indxs(1, 0)].transpose() << std::endl;
        std::exit(-1);
      }
    }
  }

  // get cells
  datastructure::CrsMapUncompressed<IndexType> mesh_cells;
  const vtkIdType n_cells = unstructured_grid->GetNumberOfCells();
  for (vtkIdType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);
    const int32_t n_points = static_cast<int32_t>(cell->GetNumberOfPoints());
    for (int32_t j = 0; j < n_points; ++j) {
      mesh_cells.getRow(i).push_back(cell->GetPointId(j));
    }

    if (cell->GetCellType() == VTK_TRIANGLE) {
      const auto p1 = mesh_vtxs[mesh_cells.getRow(i)[0]];
      const auto p2 = mesh_vtxs[mesh_cells.getRow(i)[1]];
      const auto p3 = mesh_vtxs[mesh_cells.getRow(i)[2]];
      const double cross =
          (p2 - p1).x() * (p3 - p1).y() - (p2 - p1).y() * (p3 - p1).x();
      if (cross < 0.0) {
        const auto tmp = mesh_cells.getRow(i)[0];
        mesh_cells.getRow(i)[0] = mesh_cells.getRow(i)[1];
        mesh_cells.getRow(i)[1] = tmp;
      }
    }
  }

  return Mesh2D<FloatType, IndexType>{mesh_vtxs, mesh_cells};
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements) {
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

template Mesh2D<double, int32_t> read<double, int32_t>(
    const std::string&, bool);
template Mesh2D<double, uint32_t> read<double, uint32_t>(
    const std::string&, bool);
template Mesh2D<double, int64_t> read<double, int64_t>(
    const std::string&, bool);
template Mesh2D<double, uint64_t> read<double, uint64_t>(
    const std::string&, bool);

template Mesh2D<double, int32_t> rectangle<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool);
template Mesh2D<double, uint32_t> rectangle<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool);
template Mesh2D<double, int64_t> rectangle<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool);
template Mesh2D<double, uint64_t> rectangle<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool);

}  // namespace mesh2d

}  // namespace geometry
}  // namespace vulpes
