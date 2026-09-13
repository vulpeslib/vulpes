// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/geometry/mesh/mesh_2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <vtkCell.h>
#include <vtkCellArray.h>
#include <vtkGenericDataObjectReader.h>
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
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, typename IndexType>
void Mesh2D<FloatType, IndexType>::fixVertexAndFacetsOrders() {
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
    for (std::size_t i = 1; i < edges_as_vtx_pairs.size(); ++i) {
      std::array<IndexType, 3> next;
      for (std::size_t j = 0; j < edges_as_vtx_pairs.size(); ++j) {
        if (edges_as_vtx_pairs[j][0] == curr_cell_vtxs[i - 1]) {
          next = edges_as_vtx_pairs[j];
          break;
        }
      }
      curr_cell_vtxs[i] = next[1];
      curr_cell_facets[i - 1] = next[2];
    }
    // fill last edge
    const auto iback = edges_as_vtx_pairs.size() - 1;
    for (std::size_t j = 0; j < edges_as_vtx_pairs.size(); ++j) {
      if (edges_as_vtx_pairs[j][0] == curr_cell_vtxs[iback]) {
        curr_cell_facets[iback] = edges_as_vtx_pairs[j][2];
        break;
      }
    }
  }
  // fix the convention that `this->m_facet_to_vtx[fid]` is sorted
  for (IndexType fid = 0; fid < this->m_facet_to_vtx.size(); ++fid) {
    if (this->m_facet_to_vtx[fid][0] > this->m_facet_to_vtx[fid][1]) {
      std::swap(this->m_facet_to_vtx[fid][0], this->m_facet_to_vtx[fid][1]);
      std::swap(this->m_facet_to_cell[fid][0], this->m_facet_to_cell[fid][1]);
    }
  }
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
        if (it->second[wrong_orientation] == static_cast<IndexType>(-1)) {
          it->second[wrong_orientation] = cell_id;
        } else {
          assert(
              it->second[1 - wrong_orientation] == static_cast<IndexType>(-1));
          it->second[1 - wrong_orientation] = cell_id;
        }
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
Mesh2D<FloatType, IndexType> Mesh2D<FloatType, IndexType>::subMesh(
    const std::vector<IndexType>& cell_ids) const {
  auto cell_to_vtx = this->m_cell_to_vtx.slice(cell_ids);
  std::vector<IndexType> vtx_old_to_new(this->m_vertexes.size(), UNDEF);
  std::vector<IndexType> new_vtxs_ids;
  for (std::size_t i = 0; i < cell_to_vtx.data().size(); ++i) {
    const auto old_vtx_id = cell_to_vtx.data()[i];
    if (vtx_old_to_new[old_vtx_id] == UNDEF) {
      vtx_old_to_new[old_vtx_id] = new_vtxs_ids.size();
      new_vtxs_ids.push_back(old_vtx_id);
    }
    cell_to_vtx.data()[i] = vtx_old_to_new[old_vtx_id];
  }
  return Mesh2D{vutils::slice(this->m_vertexes, new_vtxs_ids), cell_to_vtx};
}

template class Mesh2D<double, int32_t>;
template class Mesh2D<double, uint32_t>;
template class Mesh2D<double, int64_t>;
template class Mesh2D<double, uint64_t>;

namespace mesh2d {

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

using CellIntersectStatusType = int8_t;
enum CellIntersectStatus : CellIntersectStatusType {
  BND = 0,
  INTERNAL = 1,
  EXTERNAL = 2
};
using CartesianCellStatues = Eigen::Matrix<CellIntersectStatusType, -1, -1>;
template <typename IndexType>
using CartCellToFineFacet = datastructure::CrsMap<IndexType, IndexType>;

template <typename FloatType, typename IndexType>
std::pair<CartesianCellStatues, CartCellToFineFacet<IndexType>>
findBoundaryCartCells(
    const Mesh2D<FloatType, IndexType>& mesh,
    const std::array<std::vector<FloatType>, 2>& grids) {
  constexpr IndexType UNDEF = static_cast<IndexType>(-1);
  const auto cart_rows = grids[0].size() - 1;
  const auto cart_cols = grids[1].size() - 1;
  CartesianCellStatues cartesian_cell_intersect =
      CartesianCellStatues::Constant(cart_rows, cart_cols, EXTERNAL);
  datastructure::CrsMapUncompressed<IndexType> cart_cell_to_facet_uncpr;
  cart_cell_to_facet_uncpr.resize(cartesian_cell_intersect.size());
  for (IndexType fid = 0; fid < mesh.getFacetToCellMap().size(); ++fid) {
    // if not boundary (i.e. facet belongs to 2 cells), skip
    if ((mesh.getFacetToCellMap()[fid][0] != UNDEF) &&
        (mesh.getFacetToCellMap()[fid][1] != UNDEF)) {
      continue;
    }
    // Amanatides & Woo algorithm
    // https://github.com/cgyurgyik/fast-voxel-traversal-algorithm/blob/master/overview/FastVoxelTraversalOverview.md
    const auto vtx1 = mesh.getVertexes()[mesh.getFacetToVtxMap()[fid][0]];
    const auto vtx2 = mesh.getVertexes()[mesh.getFacetToVtxMap()[fid][1]];

    Eigen::Vector<int64_t, 2> start_idx, end_idx, step;
    Point<FloatType, 2> t_max, t_delta;
    Point<FloatType, 2> direction = vtx2 - vtx1;

    // Compute start and end indices, step, t_delta and t_max for each axis
    for (std::size_t d = 0; d < 2; ++d) {
      const auto& grid = grids[d];
      const auto it0 = std::upper_bound(grid.begin(), grid.end(), vtx1[d]);
      assert(it0 > grid.begin());
      const auto it1 = std::upper_bound(grid.begin(), grid.end(), vtx2[d]);
      assert(it1 > grid.begin());
      start_idx[d] = std::distance(grids[d].begin(), it0) - 1;
      end_idx[d] = std::distance(grids[d].begin(), it1) - 1;
      step[d] = (direction[d] > 0) ? 1 : -1;

      const FloatType dist_to_boundary =
          (step[d] > 0) ? grids[d][start_idx[d] + 1] - vtx1[d]
                        : vtx1[d] - grids[d][start_idx[d]];

      t_delta[d] = (direction[d] != 0)
                       ? std::abs((grids[d][1] - grids[d][0]) / direction[d])
                       : std::numeric_limits<FloatType>::infinity();
      t_max[d] = (direction[d] != 0)
                     ? dist_to_boundary / std::abs(direction[d])
                     : std::numeric_limits<FloatType>::infinity();
    }

    Eigen::Vector<int64_t, 2> cell = start_idx;
    while (true) {
      cartesian_cell_intersect(cell[0], cell[1]) = BND;
      cart_cell_to_facet_uncpr[cell[0] * cart_cols + cell[1]].push_back(fid);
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
  return {cartesian_cell_intersect, cart_cell_to_facet};
}

// WARNING: we suppose that a cell is internal if there is at least
// a vertex inside it. This assumption is reasonable only if the
// cartesian grid is much more coarse that the original grid
template <typename FloatType, typename IndexType>
void findInternalCartCells(
    const Mesh2D<FloatType, IndexType>& mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    CartesianCellStatues& cart_cell_intersect) {
  for (const auto& vtx : mesh.getVertexes()) {
    std::array<std::size_t, 2> cart_id;
    for (std::size_t d = 0; d < 2; ++d) {
      const auto& grid = grids[d];
      const auto it = std::upper_bound(grid.begin(), grid.end(), vtx[d]);
      cart_id[d] = std::distance(grid.begin(), it);
      assert(cart_id[d] > 0);
      cart_id[d]--;
      if (*it == vtx[d] && (grid.begin() != it)) {
        std::cout << "WARNING: Point in landing exactly on cartesian grid"
                  << std::endl;
      }
    }
    if (cart_cell_intersect(cart_id[0], cart_id[1]) == EXTERNAL) {
      cart_cell_intersect(cart_id[0], cart_id[1]) = INTERNAL;
    }
  }
}

template <typename FloatType, typename IndexType>
auto extractInternalVtxsAndCells(
    const Mesh2D<FloatType, IndexType>& cart_mesh,
    const CartesianCellStatues& cart_cell_intersect) {
  constexpr auto UNDEF = static_cast<IndexType>(-1);
  std::vector<Point<FloatType, 2>> new_vtxs;
  std::vector<IndexType> vtx_old_to_new(cart_mesh.getVertexes().size(), UNDEF);
  datastructure::CrsMapUncompressed<IndexType> new_cell_to_vtxs;
  const auto cart_cols = cart_cell_intersect.cols();
  for (Eigen::Index i = 0; i < cart_cell_intersect.rows(); ++i) {
    for (Eigen::Index j = 0; j < cart_cell_intersect.cols(); ++j) {
      if (cart_cell_intersect(i, j) == EXTERNAL) {
        continue;
      }
      if (cart_cell_intersect(i, j) == INTERNAL) {
        new_cell_to_vtxs.emplace_back();
      }
      const auto cell_id = i * cart_cols + j;
      for (const auto vid : cart_mesh.getCellToVtxMap()[cell_id]) {
        if (vtx_old_to_new[vid] == UNDEF) {
          vtx_old_to_new[vid] = new_vtxs.size();
          new_vtxs.push_back(cart_mesh.getVertexes()[vid]);
        }
        if (cart_cell_intersect(i, j) == INTERNAL) {
          new_cell_to_vtxs.back().push_back(vtx_old_to_new[vid]);
        }
      }
    }
  }
  return std::tuple{new_vtxs, new_cell_to_vtxs, vtx_old_to_new};
}

// map two edges (fine v1, fine v2, cartesian facet) to the id of the vertex
// they intersect
template <typename IndexType>
using EdgeIntersection = std::array<IndexType, 3>;

template <typename IndexType>
using EdgeIntersectionTable = std::map<EdgeIntersection<IndexType>, IndexType>;

template <typename IndexType>
using IntersectionPtr = typename EdgeIntersectionTable<IndexType>::iterator;

template <typename FloatType, typename IndexType>
auto intersectCartCellWithFineFacet(
    const Mesh2D<FloatType, IndexType>& mesh,
    const Mesh2D<FloatType, IndexType>& cart_mesh,
    const CartCellToFineFacet<IndexType>& cart_cell_to_fine_facet,
    IndexType ccid,
    IndexType fvid1,
    IndexType fvid2,
    EdgeIntersectionTable<IndexType>& edges_intersections,
    std::vector<Point<FloatType, 2>>& new_vtxs) {
  constexpr IndexType UNDEF = static_cast<IndexType>(-1);
  constexpr FloatType EPS = 1e3 * std::numeric_limits<FloatType>::epsilon();
  const auto& f_vtxs = mesh.getVertexes();
  const auto fvtx1 = f_vtxs[fvid1];
  const auto fvtx2 = f_vtxs[fvid2];

  std::vector<IntersectionPtr<IndexType>> intersections;

  for (std::size_t lcfid = 0; lcfid < 4; ++lcfid) {
    if (intersections.size() == 2) {
      break;
    }
    const IndexType cfid = cart_mesh.getCellToFacetMap()[ccid][lcfid];
    const EdgeIntersection<IndexType> intersect_key = {fvid1, fvid2, cfid};
    auto [edge_intersection_it, inserted] =
        edges_intersections.emplace(intersect_key, UNDEF);

    // check if we already computed the intersection
    if (!inserted) {
      if (edge_intersection_it->second != UNDEF) {
        intersections.push_back(edge_intersection_it);
      }
      continue;
    }

    const auto& cvtxs = cart_mesh.getVertexes();
    const auto& c_facet_to_vtx = cart_mesh.getFacetToVtxMap();
    const auto cvtx1 = cvtxs[c_facet_to_vtx[cfid][0]];
    const auto cvtx2 = cvtxs[c_facet_to_vtx[cfid][1]];

    const Point<FloatType, 2> cmin = cvtx1.cwiseMin(cvtx2);
    const Point<FloatType, 2> cmax = cvtx1.cwiseMax(cvtx2);
    const Point<FloatType, 2> fmin = fvtx1.cwiseMin(fvtx2);
    const Point<FloatType, 2> fmax = fvtx1.cwiseMax(fvtx2);

    // bounding box do not intersect
    if (!((cmin.array() <= fmax.array()).all() &&
          (fmin.array() <= cmax.array()).all())) {
      continue;
    }

    // compute the segment intersection
    const Point<FloatType, 2> p = fvtx1;
    const Point<FloatType, 2> r = fvtx2 - fvtx1;
    const Point<FloatType, 2> q = cvtx1;
    const Point<FloatType, 2> s = cvtx2 - cvtx1;
    const FloatType rxs = r[0] * s[1] - r[1] * s[0];
    const Point<FloatType, 2> q_p = q - p;
    const FloatType qpxr = q_p[0] * r[1] - q_p[1] * r[0];

    // segments are (almost) parallel
    if (std::abs(rxs) < EPS) {
      std::cout << "WARNING: parallel segments in clipping, skipping. "
                   "Cartesian cell id:"
                << ccid << ". Cartesian edge with vertices:\n ["
                << cvtx1.transpose() << "], [" << cvtx2.transpose()
                << "]\n and fine mesh edge with vertices:\n["
                << fvtx1.transpose() << "], [" << fvtx2.transpose() << "]"
                << std::endl;
      continue;
    }

    const FloatType t = (q_p[0] * s[1] - q_p[1] * s[0]) / rxs;
    const FloatType u = qpxr / rxs;

    // lines are not parallel but they do not intersect
    if (!(t >= -EPS && t <= 1.0 + EPS && u >= -EPS && u <= 1.0 + EPS)) {
      continue;
    }

    // add new intersection point
    const Point<FloatType, 2> intersect_vtx = p + t * r;
    edge_intersection_it->second = new_vtxs.size();
    new_vtxs.push_back(intersect_vtx);
    intersections.push_back(edge_intersection_it);
  }
  return intersections;
}

template <typename FloatType, typename IndexType>
IndexType findCartVtxOnTheRight(
    const Mesh2D<FloatType, IndexType>& mesh,
    const Mesh2D<FloatType, IndexType>& cart_mesh,
    IntersectionPtr<IndexType> intersection,
    bool right = true) {
  const auto& cvtxs = cart_mesh.getVertexes();
  const auto& c_facet_to_vtx = cart_mesh.getFacetToVtxMap();
  const auto cfid = intersection->first[2];
  const auto fvtx1 = mesh.getVertexes()[intersection->first[0]];
  const auto fvtx2 = mesh.getVertexes()[intersection->first[1]];
  const auto cvtx1 = cvtxs[c_facet_to_vtx[cfid][0]];
  const auto cvtx2 = cvtxs[c_facet_to_vtx[cfid][1]];
  const Point<FloatType, 2> dir = fvtx2 - fvtx1;
  const Point<FloatType, 2> rel1 = cvtx1 - fvtx1;
  const Point<FloatType, 2> rel2 = cvtx2 - fvtx1;
  const FloatType cross1 = dir[0] * rel1[1] - dir[1] * rel1[0];
  const FloatType cross2 = dir[0] * rel2[1] - dir[1] * rel2[0];
  assert((cross1 * cross2 < 0) && (cross1 != cross2));
  if (right) {
    return c_facet_to_vtx[cfid][cross1 < cross2];
  } else {
    return c_facet_to_vtx[cfid][cross1 > cross2];
  }
}

template <typename FloatType, typename IndexType>
auto splitFacetsIntoSequencesOfVtxs(
    const Mesh2D<FloatType, IndexType>& mesh,
    const CartCellToFineFacet<IndexType>& cart_cell_to_fine_facet,
    const std::array<std::vector<FloatType>, 2>& grids,
    IndexType ccid) {
  constexpr IndexType UNDEF = static_cast<IndexType>(-1);
  // compute cart cell bbox
  const auto ncols = grids[1].size() - 1;
  const auto crow = ccid / ncols;
  const auto ccol = ccid % ncols;
  const auto isInside = [&grids, &mesh, crow, ccol](IndexType fvid) {
    const Point<FloatType, 2> vtx = mesh.getVertexes()[fvid];
    return (vtx[0] > grids[0][crow]) && (vtx[0] <= grids[0][crow + 1]) &&
           (vtx[1] > grids[1][ccol]) && (vtx[1] <= grids[1][ccol + 1]);
  };
  // compute connectivity map of vertices
  const auto fine_facets = cart_cell_to_fine_facet[ccid];
  boost::unordered_flat_map<IndexType, IndexType> fvid_next;
  boost::unordered_flat_map<IndexType, IndexType> vtx_cnt;
  const auto& f_facet_to_vtx = mesh.getFacetToVtxMap();
  for (const auto ffid : fine_facets) {
    if (mesh.getFacetToCellMap()[ffid][0] == UNDEF) {
      fvid_next[f_facet_to_vtx[ffid][1]] = f_facet_to_vtx[ffid][0];
    } else {
      assert(mesh.getFacetToCellMap()[ffid][1] == UNDEF);
      fvid_next[f_facet_to_vtx[ffid][0]] = f_facet_to_vtx[ffid][1];
    }
    vtx_cnt[f_facet_to_vtx[ffid][0]]++;
    vtx_cnt[f_facet_to_vtx[ffid][1]]++;
  }
  // traverse the connectivity map for each vertex that is a starting point
  std::vector<std::vector<IndexType>> fvid_seqs;
  for (const auto [fvid, cnt] : vtx_cnt) {
    if ((cnt == 1) && fvid_next.contains(fvid)) {
      auto curr_fvid = fvid;
      fvid_seqs.push_back({curr_fvid});
      while (fvid_next.contains(curr_fvid)) {
        // if the sequence of vtxs gets outside, we add one extra cut
        if ((fvid_seqs.back().size() > 1) && (!isInside(curr_fvid))) {
          fvid_seqs.push_back({curr_fvid});
        }
        const auto next_fvid = fvid_next[curr_fvid];
        fvid_seqs.back().push_back(next_fvid);
        curr_fvid = next_fvid;
      }
    }
  }
  return fvid_seqs;
}

template <typename FloatType, typename IndexType>
auto createNewCell(
    const Mesh2D<FloatType, IndexType>& mesh,
    const Mesh2D<FloatType, IndexType>& cart_mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    const CartCellToFineFacet<IndexType>& cart_cell_to_fine_facet,
    const CartesianCellStatues& cart_cell_intersect,
    const std::vector<IndexType>& old_to_new_cart_vid,
    const std::vector<IndexType>& fvid_seq,
    IndexType ccid,
    EdgeIntersectionTable<IndexType>& edges_intersections,
    std::vector<Point<FloatType, 2>>& new_vtxs,
    datastructure::CrsMapUncompressed<IndexType>& new_cell_to_vtxs,
    Eigen::Map<Eigen::Vector4i> cvid_cnt) {
  const auto& f_vtxs = mesh.getVertexes();
  const auto& f_facet_to_cell = mesh.getFacetToCellMap();
  const auto& f_facet_to_vtx = mesh.getFacetToVtxMap();
  std::vector<IntersectionPtr<IndexType>> intersections(2);
  new_cell_to_vtxs.emplace_back();
  if (fvid_seq.size() == 2) {
    intersections = intersectCartCellWithFineFacet(
        mesh, cart_mesh, cart_cell_to_fine_facet, ccid, fvid_seq[0],
        fvid_seq[1], edges_intersections, new_vtxs);
    assert(intersections.size() == 2);
    // order intersections to follow fine edge orientation
    // we compare them using the distance from the first fine vertex
    // we assume they are all aligned
    const Point<FloatType, 2> fvtx1 = mesh.getVertexes()[fvid_seq[0]];
    const Point<FloatType, 2> ivtx1 = new_vtxs[intersections[0]->second];
    const Point<FloatType, 2> ivtx2 = new_vtxs[intersections[1]->second];
    const FloatType t1 = (ivtx1 - fvtx1).squaredNorm();
    const FloatType t2 = (ivtx2 - fvtx1).squaredNorm();
    if (t2 < t1) {
      std::swap(intersections[0], intersections[1]);
    }
    new_cell_to_vtxs.back().push_back(intersections[0]->second);
    new_cell_to_vtxs.back().push_back(intersections[1]->second);
  } else {
    const auto intersections_begin = intersectCartCellWithFineFacet(
        mesh, cart_mesh, cart_cell_to_fine_facet, ccid, fvid_seq[0],
        fvid_seq[1], edges_intersections, new_vtxs);
    assert(intersections_begin.size() == 1);
    new_cell_to_vtxs.back().push_back(intersections_begin[0]->second);
    for (std::size_t i = 1; i < fvid_seq.size() - 1; ++i) {
      new_cell_to_vtxs.back().push_back(new_vtxs.size());
      new_vtxs.push_back(f_vtxs[fvid_seq[i]]);
    }
    const auto intersections_end = intersectCartCellWithFineFacet(
        mesh, cart_mesh, cart_cell_to_fine_facet, ccid,
        fvid_seq[fvid_seq.size() - 2], fvid_seq.back(), edges_intersections,
        new_vtxs);
    assert(intersections_end.size() == 1);
    new_cell_to_vtxs.back().push_back(intersections_end[0]->second);
    intersections[0] = intersections_begin[0];
    intersections[1] = intersections_end[0];
  }

  const auto cvid_begin =
      findCartVtxOnTheRight(mesh, cart_mesh, intersections[1], true);
  const auto cvid_end =
      findCartVtxOnTheRight(mesh, cart_mesh, intersections[0], false);

  // compute cartesian part of new cell
  std::size_t lcvid_begin = 0;
  const auto c_cell_vtxs = cart_mesh.getCellToVtxMap()[ccid];
  while (c_cell_vtxs[lcvid_begin] != cvid_begin) {
    lcvid_begin++;
  }
  if (cvid_begin == cvid_end) {
    // patological case with entrance and exit of fine grid on same
    // cartesian edge
    const auto ivtx1 = new_vtxs[intersections[0]->second];
    const auto ivtx2 = new_vtxs[intersections[1]->second];
    const auto cvtx = cart_mesh.getVertexes()[cvid_end];
    const FloatType t1 = (ivtx1 - cvtx).squaredNorm();
    const FloatType t2 = (ivtx2 - cvtx).squaredNorm();
    // we have to add all the vertexes of cartesian cell
    // thus we start by forcing the first step
    if (t2 < t1) {
      new_cell_to_vtxs.back().push_back(old_to_new_cart_vid[cvid_end]);
      cvid_cnt[lcvid_begin] = 1;
      lcvid_begin = (lcvid_begin + 1) % 4;
    }
  }
  while (c_cell_vtxs[lcvid_begin] != cvid_end) {
    const auto cvid = c_cell_vtxs[lcvid_begin];
    new_cell_to_vtxs.back().push_back(old_to_new_cart_vid[cvid]);
    cvid_cnt[lcvid_begin] = 1;
    lcvid_begin = (lcvid_begin + 1) % 4;
  }
}

template <typename FloatType, typename IndexType>
auto mergeLastCell(
    const Mesh2D<FloatType, IndexType>& mesh,
    const Mesh2D<FloatType, IndexType>& cart_mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    const CartCellToFineFacet<IndexType>& cart_cell_to_fine_facet,
    const CartesianCellStatues& cart_cell_intersect,
    const std::vector<IndexType>& old_to_new_cart_vid,
    const std::vector<std::vector<IndexType>>& fvid_seqs,
    const Eigen::Matrix4Xi& cvid_cnt,
    IndexType ccid,
    const std::vector<Point<FloatType, 2>>& new_vtxs,
    datastructure::CrsMapUncompressed<IndexType>& new_cell_to_vtxs) {
  const Eigen::VectorXi sum = cvid_cnt.rowwise().sum();
  const IndexType nccol = grids[1].size() - 1;
  const auto crow = ccid / nccol;
  const auto ccol = ccid % nccol;
  // find common vertex, and which prev cell is superimposed
  Eigen::Index lcvid = 0, sid = 0;
  while (sum[lcvid] <= 1) {
    lcvid++;
  };
  while (cvid_cnt(lcvid, sid) == 0) {
    sid++;
  };
  const auto c_cell_vtxs = cart_mesh.getCellToVtxMap()[ccid];
  const auto first_elem = old_to_new_cart_vid[c_cell_vtxs[lcvid]];
  auto& last_cell = new_cell_to_vtxs.back();
  auto& superimposed_cell =
      new_cell_to_vtxs[new_cell_to_vtxs.size() - fvid_seqs.size() + sid];
  // rotate cell to start with the common vtx
  const auto rotate = [&](auto& v, auto e) {
    const auto it = std::find(v.begin(), v.end(), e);
    assert(it != v.end());
    std::rotate(v.begin(), it, v.end());
  };
  rotate(last_cell, first_elem);
  rotate(superimposed_cell, first_elem);
  std::vector<IndexType> cart_cell;
  for (const auto cvid : c_cell_vtxs) {
    cart_cell.push_back(old_to_new_cart_vid[cvid]);
  }
  rotate(cart_cell, first_elem);
  // extract the cut from last cell
  auto it_begin = last_cell.begin();
  while (std::find(cart_cell.begin(), cart_cell.end(), *it_begin) !=
         cart_cell.end()) {
    it_begin++;
  }
  auto it_end = it_begin + 1;
  while ((it_end != last_cell.end()) &&
         (std::find(cart_cell.begin(), cart_cell.end(), *it_end) ==
          cart_cell.end())) {
    it_end++;
  }
  std::vector<IndexType> cut(it_begin, it_end);
  // for each point of the superimposed, find if on bnd of ccell
  // if yes, compute angle and find point of insertion
  const FloatType x0 = grids[0][crow];
  const FloatType y0 = grids[1][ccol];
  const FloatType x1 = grids[0][crow + 1];
  const FloatType y1 = grids[1][ccol + 1];
  const auto onBoundary = [&](auto vid) {
    constexpr auto EPS = 1e4 * std::numeric_limits<FloatType>::epsilon();
    const auto x = new_vtxs[vid][0];
    const auto y = new_vtxs[vid][1];
    const bool on_bottom =
        (std::abs(y - y0) <= EPS) && (x >= x0 - EPS && x <= x1 + EPS);
    const bool on_top =
        (std::abs(y - y1) <= EPS) && (x >= x0 - EPS && x <= x1 + EPS);
    const bool on_left =
        (std::abs(x - x0) <= EPS) && (y >= y0 - EPS && y <= y1 + EPS);
    const bool on_right =
        (std::abs(x - x1) <= EPS) && (y >= y0 - EPS && y <= y1 + EPS);
    return on_bottom || on_top || on_left || on_right;
  };
  const FloatType xc = (x0 + x1) / 2;
  const FloatType yc = (y0 + y1) / 2;
  std::vector<IndexType> bnd_vid;
  for (auto vid : superimposed_cell) {
    if (onBoundary(vid)) {
      bnd_vid.push_back(vid);
    }
  }
  const auto calculateAngle = [&](auto vid) {
    const auto vtx = new_vtxs[vid];
    return std::atan2(vtx[1] - yc, vtx[0] - xc);
  };
  const auto angle = calculateAngle(cut[0]);

  IndexType ins_vid = -1;
  for (std::size_t i = 0; i < bnd_vid.size(); ++i) {
    const auto current_angle = calculateAngle(bnd_vid[i]);
    const auto next_angle = calculateAngle(bnd_vid[(i + 1) % bnd_vid.size()]);
    if (current_angle > next_angle) {
      if (angle > current_angle || angle < next_angle) {
        ins_vid = bnd_vid[i];
        break;
      }
    } else if (angle >= current_angle && angle < next_angle) {
      ins_vid = bnd_vid[i];
      break;
    }
  }

  // merge cells together
  datastructure::SmallVector<IndexType, 16> merged_cell;
  {
    IndexType i = 0;
    for (; i < superimposed_cell.size(); ++i) {
      merged_cell.push_back(superimposed_cell[i]);
      if (superimposed_cell[i] == ins_vid) {
        break;
      }
    }
    for (auto it = it_begin; it != it_end; ++it) {
      merged_cell.push_back(*it);
    }
    i++;
    // check if the cut is cutting corners of the cartesian cell
    const auto ins_end_angle = calculateAngle(*(it_end - 1));
    const auto first_new_angle = calculateAngle(superimposed_cell[i]);
    if (ins_end_angle > first_new_angle) {
      for (; i < superimposed_cell.size(); ++i) {
        if (ins_end_angle < calculateAngle(superimposed_cell[i])) {
          break;
        }
      }
    } else if (ins_end_angle < 0 && first_new_angle > 0) {
      for (; i < superimposed_cell.size(); ++i) {
        if (calculateAngle(superimposed_cell[i]) < 0) {
          break;
        }
      }
      for (; i < superimposed_cell.size(); ++i) {
        if (ins_end_angle < calculateAngle(superimposed_cell[i])) {
          break;
        }
      }
    }
    // add the remaining points
    for (; i < superimposed_cell.size(); ++i) {
      merged_cell.push_back(superimposed_cell[i]);
    }
  }
  superimposed_cell = merged_cell;

  // remove last cell (we have merged it) and update table
  new_cell_to_vtxs.resize(new_cell_to_vtxs.size() - 1);
}

template <typename FloatType, typename IndexType>
auto clipBoundaryCells(
    const Mesh2D<FloatType, IndexType>& mesh,
    const Mesh2D<FloatType, IndexType>& cart_mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    const CartCellToFineFacet<IndexType>& cart_cell_to_fine_facet,
    const CartesianCellStatues& cart_cell_intersect,
    const std::vector<IndexType>& old_to_new_cart_vid,
    std::vector<Point<FloatType, 2>>& new_vtxs,
    datastructure::CrsMapUncompressed<IndexType>& new_cell_to_vtxs) {
  // map two edges (fine, cartesian) to the id of the vertex they intersect
  EdgeIntersectionTable<IndexType> edges_intersections;
  // for each cartesia cell
  const auto n_cart_cells = static_cast<IndexType>(cart_cell_intersect.size());
  assert(n_cart_cells == cart_cell_to_fine_facet.size());
  for (IndexType ccid = 0; ccid < n_cart_cells; ++ccid) {
    const auto crow = ccid / cart_cell_intersect.cols();
    const auto ccol = ccid % cart_cell_intersect.cols();
    if (cart_cell_intersect(crow, ccol) != BND) {
      continue;
    }
    // split into ordered vertices sequences
    const auto fvid_seqs = splitFacetsIntoSequencesOfVtxs(
        mesh, cart_cell_to_fine_facet, grids, ccid);

    // create a new cell for each sequence
    // we may need to merge it with another if they have common vtxs
    Eigen::Matrix4Xi cvid_cnt = Eigen::Matrix4Xi::Zero(4, fvid_seqs.size());
    for (std::size_t sid = 0; sid < fvid_seqs.size(); ++sid) {
      createNewCell(
          mesh, cart_mesh, grids, cart_cell_to_fine_facet, cart_cell_intersect,
          old_to_new_cart_vid, fvid_seqs[sid], ccid, edges_intersections,
          new_vtxs, new_cell_to_vtxs,
          Eigen::Map<Eigen::Vector4i>{cvid_cnt.col(sid).data(), 4});
      // check if the new created cell is superimposed with old one
      // by checking if there are common cartesian vertices
      const Eigen::VectorXi sum = cvid_cnt.rowwise().sum();
      if (sum.maxCoeff() > 1) {
        mergeLastCell<FloatType, IndexType>(
            mesh, cart_mesh, grids, cart_cell_to_fine_facet,
            cart_cell_intersect, old_to_new_cart_vid, fvid_seqs, cvid_cnt, ccid,
            new_vtxs, new_cell_to_vtxs);
        cvid_cnt.col(sid).setZero();
      }
    }
  }
}

template <typename FloatType, typename IndexType>
std::vector<IndexType> computeAgglomerationIndicator(
    const Mesh2D<FloatType, IndexType>& new_mesh,
    FloatType standard_measure,
    FloatType agglomeration_threshold) {
  // compute the area of each cell
  std::vector<FloatType> measure(new_mesh.numCells(), 0.0);
  for (IndexType cid = 0; cid < new_mesh.numCells(); ++cid) {
    const auto cell_vtx_ids = new_mesh.getCellToVtxMap()[cid];
    const IndexType nvid = cell_vtx_ids.size();
    for (IndexType lvid = 0; lvid < nvid; ++lvid) {
      const auto& p1 = new_mesh.getVertexes()[cell_vtx_ids[lvid]];
      const auto& p2 = new_mesh.getVertexes()[cell_vtx_ids[(lvid + 1) % nvid]];
      measure[cid] += p1[0] * p2[1] - p2[0] * p1[1];
    }
    measure[cid] = std::abs(measure[cid]) * 0.5;
  }

  // merge cells with small area to the neighbor with largest area
  std::vector<IndexType> indicator(new_mesh.numCells());
  std::iota(indicator.begin(), indicator.end(), 0);
  for (IndexType cid = 0; cid < new_mesh.numCells(); ++cid) {
    if (measure[cid] >= agglomeration_threshold * standard_measure) {
      continue;
    }
    IndexType largest_measure_neigh_id = new_mesh.getDualMap()[cid][0];
    FloatType largest_measure_neigh = measure[largest_measure_neigh_id];
    for (const auto ncid : new_mesh.getDualMap()[cid]) {
      if (measure[ncid] > largest_measure_neigh) {
        largest_measure_neigh_id = ncid;
        largest_measure_neigh = measure[ncid];
      }
    }
    indicator[cid] = largest_measure_neigh_id;
  }
  vulpes::geometry::internal::removeEmptySets(indicator);
  return indicator;
}

}  // namespace internal

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> intersectCartesianGrid(
    const Mesh2D<FloatType, IndexType>& mesh,
    const std::array<std::vector<FloatType>, 2>& grids,
    FloatType agglomeration_threshold) {
  // find which cells of the cartesian grid intersect the mesh
  std::cout << "findBoundaryCartCells" << std::endl;
  auto [cart_cell_intersect, cart_cell_to_fine_facet] =
      internal::findBoundaryCartCells(mesh, grids);
  // find which cells of the cartesian grid are internal to the mesh
  std::cout << "findInternalCartCells" << std::endl;
  internal::findInternalCartCells(mesh, grids, cart_cell_intersect);
  // create cartesian mesh
  std::cout << "mesh2d::rectangle" << std::endl;
  const auto cart_mesh = mesh2d::rectangle<FloatType, IndexType>(
      {grids[0][0], grids[1][0]}, {grids[0].back(), grids[1].back()},
      {grids[0].size() - 1, grids[1].size() - 1});

  // TMP for debugging
  if (false) {
    MeshExporter exporter(cart_mesh);
    Eigen::MatrixXd tmp =
        cart_cell_intersect.transpose().template cast<double>();
    exporter.attachCellData(
        "CellInsertectStatus",
        Eigen::Map<const Eigen::VectorXd>{tmp.data(), tmp.size()});
    exporter.save("cartesian.vtu");
  }

  std::cout << "extractInternalVtxsAndCells" << std::endl;
  auto [new_vtxs, new_cell_to_vtxs, old_to_new_cart_vid] =
      internal::extractInternalVtxsAndCells(cart_mesh, cart_cell_intersect);
  // clip the cartesian cells that are tagged as boundary
  std::cout << "clipBoundaryCells" << std::endl;
  internal::clipBoundaryCells(
      mesh, cart_mesh, grids, cart_cell_to_fine_facet, cart_cell_intersect,
      old_to_new_cart_vid, new_vtxs, new_cell_to_vtxs);

  auto new_mesh = Mesh2D<FloatType, IndexType>(new_vtxs, new_cell_to_vtxs);
  const auto standard_measure =
      (grids[0][1] - grids[0][0]) * (grids[1][1] - grids[1][0]);
  new_mesh.getMeshTags().tags[2]["AggId"] =
      internal::computeAgglomerationIndicator(
          new_mesh, standard_measure, agglomeration_threshold);
  return new_mesh.agglomerate(new_mesh.getMeshTags().tags[2]["AggId"]);
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> mergeMeshes(
    const Mesh2D<FloatType, IndexType>& mesh_a,
    const Mesh2D<FloatType, IndexType>& mesh_b,
    FloatType atol,
    FloatType rtol) {
  const Mesh2D<FloatType, IndexType>* mesh_small = &mesh_a;
  const Mesh2D<FloatType, IndexType>* mesh_large = &mesh_b;
  if (mesh_a.getVertexes().size() < mesh_b.getVertexes().size()) {
    std::swap(mesh_small, mesh_large);
  }

  const auto smalles_edge_mesh = [](const auto& mesh) {
    FloatType smallest_edge = std::numeric_limits<FloatType>::max();
    for (IndexType eid = 0; eid < mesh.getFacetToVtxMap().size(); ++eid) {
      const auto vtx1 = mesh.getVertexes()[mesh.getFacetToVtxMap()[eid][0]];
      const auto vtx2 = mesh.getVertexes()[mesh.getFacetToVtxMap()[eid][1]];
      smallest_edge = std::min(smallest_edge, (vtx1 - vtx2).squaredNorm());
    }
    return smallest_edge;
  };
  const auto smallest_edge_a = std::sqrt(smalles_edge_mesh(mesh_a));
  const auto smallest_edge_b = std::sqrt(smalles_edge_mesh(mesh_b));
  const auto smallest_edge = std::min(smallest_edge_a, smallest_edge_b);
  std::cout << "mergeMeshes, smallest edge: " << smallest_edge << " "
            << smallest_edge_a << " " << smallest_edge_b << std::endl;

  // start by copying the large mesh
  auto vtxs = mesh_large->getVertexes();
  auto cell_to_vtx = mesh_large->getCellToVtxMap();

  // map for the vertices of the small mesh
  std::vector<IndexType> old_to_new(mesh_small->getVertexes().size());

  // find duplicate vertices
  // search the nearest point using a kdtree
  datastructure::KDTree<2> tree(
      mesh_large->getVertexes()[0].data(),
      mesh_large->getVertexes().size() * 2);
  tree.build(16, true, true);
  std::size_t collisions = 0;
  for (std::size_t i = 0; i < old_to_new.size(); ++i) {
    const auto& pt = mesh_small->getVertexes()[i];
    const auto [dists, indxs] = tree.queryKnn<2.0>(pt.data(), 1, 1);
    const auto distance = dists(0, 0);
    if ((distance <= atol) || (distance < rtol * smallest_edge)) {
      collisions++;
      old_to_new[i] = indxs(0, 0);
    } else {
      vtxs.push_back(pt);
      old_to_new[i] = vtxs.size() - 1;
    }
  }
  std::cout << "merged vtxs: " << collisions << std::endl;

  // add the cells of the small mesh
  for (IndexType cid = 0; cid < mesh_small->getCellToVtxMap().size(); ++cid) {
    for (auto vtx : mesh_small->getCellToVtxMap()[cid]) {
      cell_to_vtx.data().push_back(old_to_new[vtx]);
    }
    cell_to_vtx.indices().push_back(cell_to_vtx.data().size());
  }

  // add a merge ID
  MeshTag<2, IndexType> tags;
  tags.tags[2]["MergeID"].resize(cell_to_vtx.size(), 0);
  std::fill(
      tags.tags[2]["MergeID"].begin() + mesh_large->numCells(),
      tags.tags[2]["MergeID"].end(), 1);
  // if both meshes have the same tag, we keep it
  for (const auto& [tag_name, tag] : mesh_large->getMeshTags().tags[2]) {
    if (mesh_small->getMeshTags().tags[2].contains(tag_name)) {
      tags.tags[2][tag_name] = tag;
      const auto& mesh_small_tag =
          mesh_small->getMeshTags().tags[2].at(tag_name);
      tags.tags[2][tag_name].insert(
          tags.tags[2][tag_name].end(), mesh_small_tag.begin(),
          mesh_small_tag.end());
    }
  }
  // TODO: transfer boundary tags
  // build the mesh
  return Mesh2D{vtxs, cell_to_vtx, tags};
}

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> read(
    const std::string& filename, bool check_vtxs_unique, bool add_tags) {
  using MeshType = Mesh2D<FloatType, IndexType>;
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
    // vtkPolyDataReader doesnt work on unstructure grid
    // We read the file with GenericDataObjectReader and then downcast
    vtkNew<vtkGenericDataObjectReader> reader;
    reader->SetFileName(filename.c_str());
    reader->Update();
    vtkDataObject* data = reader->GetOutput();
    if (data->IsA("vtkUnstructuredGrid")) {
      unstructured_grid =
          vtkUnstructuredGrid::SafeDownCast(reader->GetOutput());
    }
    if (data->IsA("vtkPolyData")) {
      unstructured_grid = vtkPolyData::SafeDownCast(reader->GetOutput());
    }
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
  }

  if (check_vtxs_unique) {
    datastructure::KDTree<2> tree_vtx(&mesh_vtxs[0][0], mesh_vtxs.size() * 2);
    tree_vtx.build(16, true, true);
    // TODO: put the tolerance as a parameter or as a function of the mesh size
    double min_dist = INFINITY;
    for (std::size_t vid = 0; vid < mesh_vtxs.size(); ++vid) {
      const auto& vtx = mesh_vtxs[vid];
      const auto [dists, indxs] = tree_vtx.queryKnn<2.0>(vtx.data(), 1, 2);
      min_dist = std::min(min_dist, dists(1, 0));
      if (dists(1, 0) < 1e-8) {
        std::cout << "ERROR: Vertex collision between vertex " << vid
                  << " and vertex " << indxs(1, 0) << " with coordinates "
                  << vtx.transpose() << " and "
                  << mesh_vtxs[indxs(1, 0)].transpose() << std::endl;
        std::exit(-1);
      }
    }
    std::cout << "Min vtx2vtx dist: " << min_dist << std::endl;
  }

  // get cells
  datastructure::CrsMapUncompressed<IndexType> mesh_cells;
  const IndexType n_cells =
      static_cast<IndexType>(unstructured_grid->GetNumberOfCells());
  mesh_cells.resize(n_cells);
  for (IndexType i = 0; i < n_cells; ++i) {
    vtkCell* cell = unstructured_grid->GetCell(i);
    const vtkIdType n_points = cell->GetNumberOfPoints();
    for (vtkIdType j = 0; j < n_points; ++j) {
      mesh_cells[i].push_back(cell->GetPointId(j));
    }

    if (cell->GetCellType() == VTK_TRIANGLE) {
      const auto p1 = mesh_vtxs[mesh_cells.getRow(i)[0]];
      const auto p2 = mesh_vtxs[mesh_cells.getRow(i)[1]];
      const auto p3 = mesh_vtxs[mesh_cells.getRow(i)[2]];
      const double cross =
          (p2 - p1)[0] * (p3 - p1)[1] - (p2 - p1)[1] * (p3 - p1)[0];
      if (cross < 0.0) {
        const auto tmp = mesh_cells.getRow(i)[0];
        mesh_cells.getRow(i)[0] = mesh_cells.getRow(i)[1];
        mesh_cells.getRow(i)[1] = tmp;
      }
    }

    if (cell->GetCellType() == VTK_TRIANGLE) {
      const auto p1 = mesh_vtxs[mesh_cells.getRow(i)[0]];
      const auto p2 = mesh_vtxs[mesh_cells.getRow(i)[1]];
      const auto p3 = mesh_vtxs[mesh_cells.getRow(i)[2]];
      const double cross =
          (p2 - p1)[0] * (p3 - p1)[1] - (p2 - p1)[1] * (p3 - p1)[0];
      if (cross < 0.0) {
        const auto tmp = mesh_cells.getRow(i)[0];
        mesh_cells.getRow(i)[0] = mesh_cells.getRow(i)[1];
        mesh_cells.getRow(i)[1] = tmp;
      }
    }
  }

  // Read and store global metadata from VTK FieldData
  // Collect locally and assign to the mesh before returning
  Metadata<FloatType, IndexType> metadata;
  const auto field_data = unstructured_grid->GetFieldData();
  if (field_data && field_data->GetNumberOfArrays() > 0) {
    for (vtkIdType i = 0; i < field_data->GetNumberOfArrays(); ++i) {
      vtkAbstractArray* array = field_data->GetAbstractArray(i);
      const char* raw_name = array->GetName();
      if (!raw_name || !*raw_name) {
        std::cerr << "WARNING: Skipping unnamed field data array at index " << i
                  << "\n";
        continue;
      }
      const std::string field_name = raw_name;
      const vtkIdType n_tuples = array->GetNumberOfTuples();
      const int n_components = array->GetNumberOfComponents();

      // Only read metadata (single tuple, single component)
      // TODO: extend to multiple components if needed
      if (n_tuples != 1 || n_components != 1) {
        std::cerr << "WARNING: Not reading field data \"" << field_name
                  << "\" (not metadata: " << n_tuples << " tuples, "
                  << n_components << " components)" << std::endl;
        continue;
      }

      // Store the data based on type (only numeric types)
      if (vtkDataArray* data_array = vtkDataArray::SafeDownCast(array)) {
        const int data_type = data_array->GetDataType();
        const double value = data_array->GetComponent(0, 0);

        // Route to appropriate container based on VTK data type
        if (data_type == VTK_INT || data_type == VTK_UNSIGNED_INT ||
            data_type == VTK_LONG || data_type == VTK_UNSIGNED_LONG ||
            data_type == 16 ||
            data_type == 17) {  // VTK_LONG_LONG and VTK_UNSIGNED_LONG_LONG
          // Store as integer
          metadata.ints[field_name] = {static_cast<IndexType>(value)};
        } else if (data_type == VTK_FLOAT || data_type == VTK_DOUBLE) {
          // Store as double
          metadata.doubles[field_name] = {static_cast<FloatType>(value)};
        } else {
          // Warn about unsupported types
          std::cout << "Warning: Field metadata '" << field_name
                    << "' has unsupported type (VTK type code: " << data_type
                    << "). Skipping.\n";
        }
      }
    }
  }

  if (add_tags) {
    // Get cell's tags
    const auto cells_data = unstructured_grid->GetCellData();
    const IndexType n_cells_arrays =
        static_cast<IndexType>(cells_data->GetNumberOfArrays());

    MeshTag<2, IndexType> mesh_tag;
    // Cells tags occupy the last cell of the array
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

    // Get point data and put in tags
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

    Mesh2D<FloatType, IndexType> mesh(mesh_vtxs, mesh_cells, mesh_tag);
    // attach collected metadata only if present
    if (!metadata.doubles.empty() || !metadata.ints.empty()) {
      mesh.getMetadata() = std::move(metadata);
    }
    // Only auto-close periodic topology when tags are loaded (Index tag needed)
    if (isPeriodic(mesh)) {
      // std::cout << "INFO: Closing periodic topology of loaded mesh.\n";
      mesh = closePeriodicTopology(mesh);
    }
    return mesh;

  } else {
    Mesh2D<FloatType, IndexType> mesh(mesh_vtxs, mesh_cells);
    // attach collected metadata only if present
    if (!metadata.doubles.empty() || !metadata.ints.empty()) {
      mesh.getMetadata() = std::move(metadata);
    }
    // Note: When add_tags=false, we skip auto-closing periodic topology
    // because closePeriodicTopology() requires the Index tag to remap ghosts.
    // User must manually call closePeriodicTopology() after loading with tags.
    return mesh;
  }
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

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> collapseEdges(
    const Mesh2D<FloatType, IndexType>& mesh, FloatType edge_collapse_tol) {
  const auto& vtxs = mesh.getVertexes();
  std::vector<IndexType> small_edges;
  const IndexType n_edges = mesh.getFacetToCellMap().size();
  for (IndexType i = 0; i < n_edges; ++i) {
    const auto edge = mesh.getFacetToVtxMap().getRow(i);
    const auto& cells = mesh.getFacetToCellMap()[i];
    // if the edge does not belong to any triangle
    const auto& map = mesh.getCellToVtxMap();
    if ((cells[0] == -1 || map.getRow(cells[0]).size() > 3) &&
        (cells[1] == -1 || map.getRow(cells[1]).size() > 3)) {
      //
      const FloatType edge_dist = (vtxs[edge[0]] - vtxs[edge[1]]).norm();
      // if the edge is too small for one of the two cells
      if (edge_dist < edge_collapse_tol) {
        small_edges.push_back(i);
      }
    }
  }
  std::cout << "Small edges not belonging to triangles: " << small_edges.size()
            << std::endl;

  // remove an edge only if both its vertexes are not effected by others
  std::vector<bool> vtxs_to_remove_table(mesh.nEntity(1), 0);
  std::vector<std::array<IndexType, 2>> vtxs_to_remove;
  auto new_cell_to_vtx = mesh.getCellToVtxMap();
  for (size_t i = 0; i < small_edges.size(); ++i) {
    const auto edge_id = small_edges[i];
    const auto edge_vtx = mesh.getFacetToVtxMap().getRow(edge_id);
    if ((vtxs_to_remove_table[edge_vtx[0]]) ||
        (vtxs_to_remove_table[edge_vtx[1]])) {
      continue;
    }
    vtxs_to_remove_table[edge_vtx[0]] = true;
    vtxs_to_remove_table[edge_vtx[1]] = true;
    vtxs_to_remove.push_back({edge_vtx[0], edge_vtx[1]});
    // remove the edge for the affected cells
    for (const auto& cell : mesh.getFacetToCellMap()[edge_id]) {
      if (cell != -1) {
        for (IndexType& vtx_id : new_cell_to_vtx.getRow(cell)) {
          if (vtx_id == vtxs_to_remove.back()[0]) {
            vtx_id = -1;
          }
        }
      }
    }
  }

  std::cout << "Trying to remove " << vtxs_to_remove.size() << " edges."
            << std::endl;

  // most important bit (sign bit for signed integer, largest 2 power for
  // unsigned)
  constexpr IndexType mask = IndexType(1)
                             << IndexType(sizeof(IndexType) * 8 - 1);
  // remove points
  std::sort(
      vtxs_to_remove.begin(), vtxs_to_remove.end(),
      [](const auto& lhs, const auto& rhs) { return lhs[0] < rhs[0]; });
  // dummy to avoid `j` problem in the merge
  vtxs_to_remove.push_back({-1, -1});
  std::vector<Point<FloatType, 2>> new_vxts;
  std::vector<IndexType> vtx_old_new_table;
  IndexType j = 0;  // vtx to remove idx
  const IndexType n_vtxs = mesh.getVertexes().size();
  for (IndexType i = 0; i < n_vtxs; ++i) {
    if (vtxs_to_remove[j][0] == i) {
      // We need to substitute this vertex with its correspoinding in the edge.
      // The mapping is incomplete, so we signal with a mask that it must be
      // recomputed
      vtx_old_new_table.push_back(vtxs_to_remove[j][1] | mask);
      j++;
      continue;
    }
    vtx_old_new_table.push_back(new_vxts.size());
    new_vxts.push_back(mesh.getVertexes()[i]);
  }
  assert(
      new_vxts.size() == mesh.getVertexes().size() - vtxs_to_remove.size() + 1);

  // recompute cell to vtx map removing -1 from `new_cell_to_vtx`
  std::vector<IndexType> crs_indexes = {0};
  std::vector<IndexType> crs_data;
  for (IndexType i = 0; i < new_cell_to_vtx.size(); ++i) {
    const auto row = new_cell_to_vtx.getRow(i);
    for (const auto elem : row) {
      if (elem != -1) {
        const auto new_elem = vtx_old_new_table[elem];
        // requires recomputations since the vertex was removed
        if (mask & new_elem) {
          crs_data.push_back(vtx_old_new_table[new_elem & (~mask)]);
        } else {
          crs_data.push_back(new_elem);
        }
      }
    }
    crs_indexes.push_back(crs_data.size());
  }

  // since we do not remove cells, the cell tags should remain the same
  // TODO: transfer the other tags (edge, vtxs that change)
  MeshTag<2, IndexType> tags;
  tags.tags[2] = mesh.getMeshTags().tags[2];
  return Mesh2D(
      new_vxts,
      datastructure::CrsMap<IndexType, IndexType>(crs_data, crs_indexes), tags);
}

template Mesh2D<double, int32_t> intersectCartesianGrid<double, int32_t>(
    const Mesh2D<double, int32_t>&,
    const std::array<std::vector<double>, 2>&,
    double);

template Mesh2D<double, int32_t> mergeMeshes<double, int32_t>(
    const Mesh2D<double, int32_t>&,
    const Mesh2D<double, int32_t>&,
    double,
    double);

template Mesh2D<double, int32_t> collapseEdges(
    const Mesh2D<double, int32_t>&, double);

template Mesh2D<double, int32_t> read<double, int32_t>(
    const std::string&, bool, bool);
template Mesh2D<double, uint32_t> read<double, uint32_t>(
    const std::string&, bool, bool);
template Mesh2D<double, int64_t> read<double, int64_t>(
    const std::string&, bool, bool);
template Mesh2D<double, uint64_t> read<double, uint64_t>(
    const std::string&, bool, bool);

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

template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle_periodic(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements) {
  datastructure::CrsMapUncompressed<IndexType> cell_indices;

  const IndexType nx = n_divisions[0];
  const IndexType ny = n_divisions[1];
  const IndexType ncols = ny + 1;
  const IndexType n_all_vtx = (nx + 1) * (ny + 1);

  // Calculate the step size in x and y direction
  const FloatType x_step = (corner_b[0] - corner_a[0]) / nx;
  const FloatType y_step = (corner_b[1] - corner_a[1]) / ny;

  // Build the canonical Cartesian vertex list first.
  std::vector<Point<FloatType, 2>> all_vertices;
  all_vertices.reserve(n_all_vtx);
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      const FloatType x = corner_a[0] + i * x_step;
      const FloatType y = corner_a[1] + j * y_step;
      all_vertices.push_back({x, y});
    }
  }

  auto oldId = [ncols](IndexType i, IndexType j) { return i * ncols + j; };
  auto isGhost = [nx, ny](IndexType i, IndexType j) {
    return (i == nx) || (j == ny);
  };

  // Reorder vertices so non-ghost vertices are first and ghosts are appended.
  std::vector<IndexType> old_to_new(n_all_vtx, -1);
  IndexType next_base = 0;
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      if (!isGhost(i, j)) {
        old_to_new[oldId(i, j)] = next_base++;
      }
    }
  }
  const IndexType n_base_vtx = next_base;

  IndexType next_ghost = n_base_vtx;
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      if (isGhost(i, j)) {
        old_to_new[oldId(i, j)] = next_ghost++;
      }
    }
  }

  std::vector<Point<FloatType, 2>> vertices(n_all_vtx);
  for (IndexType oid = 0; oid < n_all_vtx; ++oid) {
    vertices[old_to_new[oid]] = all_vertices[oid];
  }

  // Generate the cell indices using the reordered vertex ids.
  for (IndexType i = 0; i < nx; ++i) {
    for (IndexType j = 0; j < ny; ++j) {
      const IndexType bottom_left = old_to_new[oldId(i, j)];
      const IndexType bottom_right = old_to_new[oldId(i + 1, j)];
      const IndexType top_left = old_to_new[oldId(i, j + 1)];
      const IndexType top_right = old_to_new[oldId(i + 1, j + 1)];
      if (tria_elements) {
        cell_indices.push_back({bottom_left, bottom_right, top_left});
        cell_indices.push_back({bottom_right, top_right, top_left});
      } else {
        cell_indices.push_back(
            {bottom_left, bottom_right, top_right, top_left});
      }
    }
  }

  Mesh2D<FloatType, IndexType> mesh{vertices, cell_indices};

  // Attach periodic metadata expected by periodic mesh utilities.
  auto& metadata = mesh.getMetadata();
  metadata.doubles["XPeriod"] = {corner_b[0] - corner_a[0]};
  metadata.doubles["YPeriod"] = {corner_b[1] - corner_a[1]};
  metadata.ints["NumVertices"] = {n_base_vtx};
  metadata.ints["NumCells"] = {static_cast<IndexType>(mesh.numCells())};
  metadata.ints["NumEdges"] = {
      static_cast<IndexType>(mesh.getFacetToVtxMap().size())};
  metadata.ints["NumPeriodicGhosts"] = {n_all_vtx - n_base_vtx};
  metadata.ints["MeshPeriodicTopologyClosed"] = {static_cast<IndexType>(0)};

  // Save explicit ghost geometry and ghost->original mapping metadata.
  std::vector<FloatType> ghost_x;
  std::vector<FloatType> ghost_y;
  std::vector<IndexType> ghost_to_original;
  ghost_x.reserve(n_all_vtx - n_base_vtx);
  ghost_y.reserve(n_all_vtx - n_base_vtx);
  ghost_to_original.reserve(n_all_vtx - n_base_vtx);

  auto& point_tags =
      mesh.getMeshTags().tags[Mesh2D<FloatType, IndexType>::VtxEnty];
  auto& index_tag = point_tags["Index"];
  index_tag.resize(vertices.size());

  // Identity on base vertices.
  for (IndexType vid = 0; vid < n_base_vtx; ++vid) {
    index_tag[vid] = vid;
  }

  // Ghost mapping rule:
  // - top ghosts map to bottom counterparts
  // - right ghosts map to left counterparts
  // - top-right corner maps to bottom-left (single ghost corner)
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      if (!isGhost(i, j)) {
        continue;
      }

      const IndexType gid = old_to_new[oldId(i, j)];
      IndexType orig_old = 0;
      if (i == nx && j == ny) {
        orig_old = oldId(0, 0);
      } else if (j == ny) {
        orig_old = oldId(i, 0);
      } else {
        orig_old = oldId(0, j);
      }

      const IndexType orig_new = old_to_new[orig_old];
      index_tag[gid] = orig_new;
      ghost_to_original.push_back(orig_new);
      ghost_x.push_back(vertices[gid][0]);
      ghost_y.push_back(vertices[gid][1]);
    }
  }

  metadata.ints["GhostVertexOriginalIndices"] = std::move(ghost_to_original);
  metadata.doubles["GhostVertices_x"] = std::move(ghost_x);
  metadata.doubles["GhostVertices_y"] = std::move(ghost_y);

  return closePeriodicTopology(mesh);
}

// ==================== MY ATTEMPT ====================
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> rectangle_periodicV2(
    const Point<FloatType, 2>& corner_a,
    const Point<FloatType, 2>& corner_b,
    const Point<IndexType, 2>& n_divisions,
    bool tria_elements,
    bool x_periodic,
    bool y_periodic) {
  const bool is_periodic = x_periodic || y_periodic;
  datastructure::CrsMapUncompressed<IndexType> cell_indices;

  // Geometry parameters
  const IndexType nx = n_divisions[0];
  const IndexType ny = n_divisions[1];
  const IndexType ncols = ny + 1;
  const IndexType n_all_vtx = (nx + 1) * (ny + 1);

  // Calculate the step size in x and y direction
  const FloatType x_step = (corner_b[0] - corner_a[0]) / nx;
  const FloatType y_step = (corner_b[1] - corner_a[1]) / ny;

  // Build the canonical Cartesian vertex list first.
  std::vector<Point<FloatType, 2>> all_vertices;
  all_vertices.reserve(n_all_vtx);
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      const FloatType x = corner_a[0] + i * x_step;
      const FloatType y = corner_a[1] + j * y_step;
      all_vertices.push_back({x, y});
    }
  }

  // Lambda used to linearize the indices
  auto oldId = [ncols](IndexType i, IndexType j) { return i * ncols + j; };

  // Lambda used to identify ghost vertices (those on the right and top edges)
  auto isGhost = [nx, ny, x_periodic, y_periodic](IndexType i, IndexType j) {
    return (i == nx && x_periodic) || (j == ny && y_periodic);
  };

  // Reorder vertices so non-ghost vertices are first and ghosts are appended.
  // old_to_new maps old indeces to new indeces
  std::vector<IndexType> old_to_new(n_all_vtx, -1);

  IndexType next_base = 0;
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      if (!isGhost(i, j)) {
        // If mesh is non periodic, there are no ghost nodes and the mapping is
        // an identity
        old_to_new[oldId(i, j)] = is_periodic ? next_base++ : oldId(i, j);
      }
    }
  }

  const IndexType n_base_vtx = next_base;

  // Now add the ghost vertices
  IndexType next_ghost = n_base_vtx;
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      if (isGhost(i, j)) {
        // Map ghost vertices to their new indices
        old_to_new[oldId(i, j)] = next_ghost++;
      }
    }
  }

  // New mapping of vertices after reordering
  // vertices holds the actual coordinates of the reordered vertices
  std::vector<Point<FloatType, 2>> vertices(n_all_vtx);
  for (IndexType oid = 0; oid < n_all_vtx; ++oid) {
    vertices[old_to_new[oid]] = all_vertices[oid];
  }

  // Generate the cell indices using the reordered vertex ids.
  for (IndexType i = 0; i < nx; ++i) {
    for (IndexType j = 0; j < ny; ++j) {
      const IndexType bottom_left = old_to_new[oldId(i, j)];
      const IndexType bottom_right = old_to_new[oldId(i + 1, j)];
      const IndexType top_left = old_to_new[oldId(i, j + 1)];
      const IndexType top_right = old_to_new[oldId(i + 1, j + 1)];
      if (tria_elements) {
        cell_indices.push_back({bottom_left, bottom_right, top_left});
        cell_indices.push_back({bottom_right, top_right, top_left});
      } else {
        cell_indices.push_back(
            {bottom_left, bottom_right, top_right, top_left});
      }
    }
  }

  Mesh2D<FloatType, IndexType> mesh{vertices, cell_indices};

  // No need for anything else if non periodic
  if (!is_periodic) {
    return mesh;
  }

  // Attach periodic metadata expected by periodic mesh utilities.
  auto& metadata = mesh.getMetadata();

  if (x_periodic) {
    metadata.doubles["XPeriod"] = {corner_b[0] - corner_a[0]};
  }
  if (y_periodic) {
    metadata.doubles["YPeriod"] = {corner_b[1] - corner_a[1]};
  }
  metadata.ints["NumVertices"] = {n_base_vtx};
  metadata.ints["NumCells"] = {static_cast<IndexType>(mesh.numCells())};
  metadata.ints["NumEdges"] = {
      static_cast<IndexType>(mesh.getFacetToVtxMap().size())};
  metadata.ints["NumPeriodicGhosts"] = {n_all_vtx - n_base_vtx};
  metadata.ints["MeshPeriodicTopologyClosed"] = {static_cast<IndexType>(0)};

  // Save explicit ghost geometry and ghost->original mapping metadata.
  std::vector<FloatType> ghost_x;
  std::vector<FloatType> ghost_y;
  std::vector<IndexType> ghost_to_original;
  ghost_x.reserve(n_all_vtx - n_base_vtx);
  ghost_y.reserve(n_all_vtx - n_base_vtx);
  ghost_to_original.reserve(n_all_vtx - n_base_vtx);

  // Find tags used to describe the vertices
  auto& point_tags =
      mesh.getMeshTags().tags[Mesh2D<FloatType, IndexType>::VtxEnty];

  // Each vertex has an index, which we use to map ghost vertices to their
  // original counterparts
  auto& index_tag = point_tags["Index"];
  index_tag.resize(vertices.size());

  // Identity on base vertices.
  // The first n_base_vtx vertices are the original vertices, so we set their
  // index tags to their own indices.
  for (IndexType vid = 0; vid < n_base_vtx; ++vid) {
    index_tag[vid] = vid;
  }

  // Ghost mapping rule:
  // - top ghosts map to bottom counterparts
  // - right ghosts map to left counterparts
  // - top-right corner maps to bottom-left (single ghost corner)
  // Remap the ghost vertex to its original counterpart. Notice that we don't
  // need to check for x_periodic and y_periodic here, because isGhost already
  // takes care of that.
  for (IndexType i = 0; i <= nx; ++i) {
    for (IndexType j = 0; j <= ny; ++j) {
      // Skip non-ghost vertices - why no iteration on ghost nodes only then?
      if (!isGhost(i, j)) {
        continue;
      }

      // Get the new index of the ghost vertex
      const IndexType gid = old_to_new[oldId(i, j)];

      // Find the old index of the original vertex that this ghost vertex
      // corresponds to
      IndexType orig_old = 0;
      if (i == nx && j == ny && x_periodic &&
          y_periodic) {  // Only biperiodic case
        orig_old = oldId(0, 0);
      } else if (j == ny && y_periodic) {
        orig_old = oldId(i, 0);
      } else {
        orig_old = oldId(0, j);
      }

      // Get the new index of the original vertex
      const IndexType orig_new = old_to_new[orig_old];

      // Set the index tag of the ghost vertex to the new index of the original
      // vertex
      index_tag[gid] = orig_new;

      // Store the ghost node for metadata (so id, x, y)
      ghost_to_original.push_back(orig_new);
      ghost_x.push_back(vertices[gid][0]);
      ghost_y.push_back(vertices[gid][1]);
    }
  }

  // Put the metadata into the mesh's metadata structure
  metadata.ints["GhostVertexOriginalIndices"] = std::move(ghost_to_original);
  metadata.doubles["GhostVertices_x"] = std::move(ghost_x);
  metadata.doubles["GhostVertices_y"] = std::move(ghost_y);

  return closePeriodicTopology(mesh);
}

template Mesh2D<double, int32_t> rectangle_periodicV2<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool,
    bool,
    bool);
template Mesh2D<double, uint32_t> rectangle_periodicV2<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool,
    bool,
    bool);
template Mesh2D<double, int64_t> rectangle_periodicV2<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool,
    bool,
    bool);
template Mesh2D<double, uint64_t> rectangle_periodicV2<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool,
    bool,
    bool);
// =================================================================================

template Mesh2D<double, int32_t> rectangle_periodic<double, int32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int32_t, 2>&,
    bool);
template Mesh2D<double, uint32_t> rectangle_periodic<double, uint32_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint32_t, 2>&,
    bool);
template Mesh2D<double, int64_t> rectangle_periodic<double, int64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<int64_t, 2>&,
    bool);
template Mesh2D<double, uint64_t> rectangle_periodic<double, uint64_t>(
    const Point<double, 2>&,
    const Point<double, 2>&,
    const Point<uint64_t, 2>&,
    bool);

// --------------------------------------------
// Bi-periodic Grid Utilities
// --------------------------------------------

// check if the mesh is periodic in both directions
// metadata contains keys "XPeriod" and "YPeriod".
template <typename FloatType, typename IndexType>
bool isPeriodic(const Mesh2D<FloatType, IndexType>& mesh) {
  const auto& md = mesh.getMetadata();
  const bool x = (md.doubles.find("XPeriod") != md.doubles.end()) ||
                 (md.ints.find("XPeriod") != md.ints.end());
  const bool y = (md.doubles.find("YPeriod") != md.doubles.end()) ||
                 (md.ints.find("YPeriod") != md.ints.end());
  return x || y;
}

// Explicit instantiation for isPeriodic (match collapseEdges pattern)
template bool isPeriodic<double, int32_t>(const Mesh2D<double, int32_t>&);

// Adjust mesh topology for periodicity in both directions
// Remove ghost vertices and update cell connectivity accordingly
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> closePeriodicTopology(
    const Mesh2D<FloatType, IndexType>& mesh) {
  // Check if the mesh is periodic
  if (!isPeriodic(mesh)) {
    // Add warning that the mesh is not periodic
    std::cerr
        << "Warning: Mesh is not periodic in neither directions. No changes "
           "made to topology."
        << std::endl;
    return mesh;  // No changes needed for non-periodic meshes
  }

  // Get metadata values
  const auto& md = mesh.getMetadata();
  // make a mutable copy we will populate with ghost info later
  auto metadata_new = mesh.getMetadata();
  assert(md.ints.contains("NumCells") && !md.ints.at("NumCells").empty());
  const IndexType n_cells = md.ints.at("NumCells").front();
  assert(md.ints.contains("NumVertices") && !md.ints.at("NumVertices").empty());
  const IndexType n_vertices = md.ints.at("NumVertices").front();
  assert(md.ints.contains("NumEdges") && !md.ints.at("NumEdges").empty());
  const IndexType n_edges = md.ints.at("NumEdges").front();
  assert(
      md.ints.contains("NumPeriodicGhosts") &&
      !md.ints.at("NumPeriodicGhosts").empty());
  const IndexType n_periodic_ghosts = md.ints.at("NumPeriodicGhosts").front();
  FloatType x_period, y_period;
  assert(
      md.doubles.contains("XPeriod") && !md.doubles.at("XPeriod").empty() ||
      md.doubles.contains("YPeriod") && !md.doubles.at("YPeriod").empty());
  if (md.doubles.contains("XPeriod") && !md.doubles.at("XPeriod").empty()) {
    x_period = static_cast<FloatType>(md.doubles.at("XPeriod").front());
  }
  if (md.doubles.contains("YPeriod") && !md.doubles.at("YPeriod").empty()) {
    y_period = static_cast<FloatType>(md.doubles.at("YPeriod").front());
  }
  (void)n_cells;
  (void)n_vertices;
  (void)n_edges;
  (void)n_periodic_ghosts;
  (void)x_period;
  (void)y_period;

  // Check if mesh has a metadata with positions of ghostcells
  if (md.ints.contains("MeshPeriodicTopologyClosed")) {
    // check value of MeshPeriodicTopologyClosed
    const auto val = md.ints.at("MeshPeriodicTopologyClosed").front();
    if (val == 1) {
      std::cout << "Mesh periodic topology already closed. No changes made."
                << std::endl;
      return mesh;
    }
  } else {  // Create a metadata key MeshPeriodicTopologyClosed and set to 0, as
            // we have not closed it yet
    metadata_new.ints["MeshPeriodicTopologyClosed"] = {0};
  }

  // Mesh data with ghosts (read from VTU)
  const auto& vertices_with_ghosts = mesh.getVertexes();
  const auto& cell_to_vtx_with_ghosts = mesh.getCellToVtxMap();
  const auto& facet_to_vtx_with_ghosts = mesh.getFacetToVtxMap();
  const auto& facet_to_cell_with_ghosts = mesh.getFacetToCellMap();

  // Get the point data Index tag if it exists
  using MeshType = Mesh2D<FloatType, IndexType>;
  const auto& point_data_tags = mesh.getMeshTags().tags[MeshType::VtxEnty];
  std::vector<IndexType> vertex_indices_ghosts2original;

  auto n_ghosts = vertices_with_ghosts.size() - n_vertices;
  // std::cout << "Periodic grid: Adjusting " << n_ghosts << " ghost entries\n";

  if (auto it = point_data_tags.find("Index"); it != point_data_tags.end()) {
    vertex_indices_ghosts2original = it->second;
  } else {
    std::cerr << "Warning: Point data tag 'Index' not found in VTU file. "
                 "Periodic topology closure cannot be done. "
                 "Returning mesh unchanged."
              << std::endl;
    return mesh;  // Bail out safely without modifying the mesh
  }

  // Build new vertex list without ghosts (keep only the first n_vertices)
  std::vector<Point<FloatType, 2>> new_vertices(
      vertices_with_ghosts.begin(), vertices_with_ghosts.begin() + n_vertices);

  // Rebuild cell-to-vertex connectivity mapping, remapping ghost indices
  // to their original vertex index using vertex_indices_ghosts2original
  // Important: the number of cells doesn't change, only the connectivity vertex
  // indices
  typename MeshType::CellToVtxMapUncompressed new_cell_to_vtx_uncompressed;
  const IndexType n_cells_map =
      static_cast<IndexType>(cell_to_vtx_with_ghosts.size());
  for (IndexType cid = 0; cid < n_cells_map; ++cid) {
    const auto row = cell_to_vtx_with_ghosts.getRow(cid);
    auto& out_row = new_cell_to_vtx_uncompressed.getRow(cid);
    // Build a temporary vector with remapped vertex indices, then assign
    std::vector<IndexType> remapped_vtx;
    remapped_vtx.reserve(row.size());

    for (const auto vid : row) {
      const IndexType original_vid =
          (vid >= n_vertices) ? vertex_indices_ghosts2original[vid] : vid;
      remapped_vtx.push_back(original_vid);
    }

    out_row.assign(remapped_vtx.begin(), remapped_vtx.end());
  }

  // Transfer tags: keep cell tags, but also preserve the original
  // (with ghosts) compressed cell->vertex map inside the cell-dimension
  // tags so downstream code can recover the ghost connectivity if needed.
  MeshTag<2, IndexType> tags;
  // copy existing cell tags
  tags.tags[MeshType::CellEnty] = mesh.getMeshTags().tags[MeshType::CellEnty];
  // store compressed map (data + indices) as two integer arrays
  {
    const auto& cdata = cell_to_vtx_with_ghosts.data();
    const auto& cindices = cell_to_vtx_with_ghosts.indices();
    tags.tags[MeshType::CellEnty]["CellToVtxMap_with_ghosts_data"] =
        std::vector<IndexType>(cdata.begin(), cdata.end());
    tags.tags[MeshType::CellEnty]["CellToVtxMap_with_ghosts_indices"] =
        std::vector<IndexType>(cindices.begin(), cindices.end());
  }

  // Also preserve ghost vertex positions in the mesh metadata as two float
  // arrays: one for X coordinates and one for Y coordinates. This keeps
  // floating-point data explicit and easy to consume.
  std::vector<FloatType> ghost_x;
  std::vector<FloatType> ghost_y;
  ghost_x.reserve(vertices_with_ghosts.size() - n_vertices);
  ghost_y.reserve(vertices_with_ghosts.size() - n_vertices);
  for (size_t vi = n_vertices; vi < vertices_with_ghosts.size(); ++vi) {
    ghost_x.push_back(static_cast<FloatType>(vertices_with_ghosts[vi][0]));
    ghost_y.push_back(static_cast<FloatType>(vertices_with_ghosts[vi][1]));
  }
  metadata_new.doubles["GhostVertices_x"] = std::move(ghost_x);
  metadata_new.doubles["GhostVertices_y"] = std::move(ghost_y);

  // Also store explicit mapping of ghost vertex indices -> original indices
  std::vector<IndexType> ghost_orig_indices;
  ghost_orig_indices.reserve(vertices_with_ghosts.size() - n_vertices);
  for (size_t vi = n_vertices; vi < vertices_with_ghosts.size(); ++vi) {
    ghost_orig_indices.push_back(vertex_indices_ghosts2original[vi]);
  }
  metadata_new.ints["GhostVertexOriginalIndices"] =
      std::move(ghost_orig_indices);

  // MMesh has been closed with respect to periodicity, so update metadata
  metadata_new.ints["MeshPeriodicTopologyClosed"] = {1};

  // In summary, the new mesh has:
  // - vertices without ghosts
  // - cell-to-vertex connectivity with ghost indices remapped to periodic
  // originals and reoriented to ensure CCW ordering
  // - cell tags storing the original compressed cell->vertex map with ghosts
  // - cell tags storing the original number of vertices, edges, cells, ghosts
  // - metadata storing ghost vertex coordinates and periodic original indices
  // map
  Mesh2D<FloatType, IndexType> out_mesh(
      new_vertices, new_cell_to_vtx_uncompressed, tags);
  out_mesh.getMetadata() = std::move(metadata_new);

  return out_mesh;
}
template Mesh2D<double, int32_t> closePeriodicTopology<double, int32_t>(
    const Mesh2D<double, int32_t>&);

// ------------------------------------------------------

// Adjust mesh topology for periodicity in both directions (reopen mesh)
// Recover ghost vertices and update cell connectivity accordingly
// This requires the mesh to have been closed with closePeriodicTopology()
template <typename FloatType, typename IndexType>
Mesh2D<FloatType, IndexType> openPeriodicTopology(
    const Mesh2D<FloatType, IndexType>& mesh) {
  // If the mesh is not periodic, nothing to do
  if (!isPeriodic(mesh)) {
    std::cerr
        << "Warning: Mesh is not periodic in neither directions. Nothing to do."
        << std::endl;
    return mesh;
  }

  // Check if mesh is closed with respect to periodicity
  const auto& md = mesh.getMetadata();
  if (md.ints.contains("MeshPeriodicTopologyClosed")) {
    const auto val = md.ints.at("MeshPeriodicTopologyClosed").front();
    if (val == 0) {
      std::cout << "Mesh periodic topology already opened. No changes made."
                << std::endl;
      return mesh;
    }
  } else {
    std::cerr << "Warning: Mesh metadata missing \"MeshPeriodicTopologyClosed\""
              << "  No changes made" << std::endl;
    return mesh;
  }

  using MeshType = Mesh2D<FloatType, IndexType>;
  // Determine number of base (non-ghost) vertices from metadata if present
  IndexType base_num_vertices = 0;
  if (md.ints.contains("NumVertices") && !md.ints.at("NumVertices").empty()) {
    base_num_vertices = md.ints.at("NumVertices").front();
  } else {
    base_num_vertices = static_cast<IndexType>(mesh.getVertexes().size());
  }

  // Read metadata where closePeriodicTopology stored ghost mapping.
  // For reopening we always require explicit ghost coordinates to be
  // present (GhostVertices_x and GhostVertices_y).
  const auto it_gidx = md.ints.find("GhostVertexOriginalIndices");
  const auto it_gx = md.doubles.find("GhostVertices_x");
  const auto it_gy = md.doubles.find("GhostVertices_y");
  if (it_gidx == md.ints.end() || it_gx == md.doubles.end() ||
      it_gy == md.doubles.end()) {
    std::cerr << "Warning: Required ghost metadata (GhostVertexOriginalIndices "
                 "or GhostVertices_x/y) not found. Cannot reopen periodic "
                 "topology."
              << std::endl;
    return mesh;
  }

  const auto& ghost_orig_idx = it_gidx->second;
  const auto& ghost_x = it_gx->second;
  const auto& ghost_y = it_gy->second;

  if (ghost_x.size() != ghost_y.size() ||
      ghost_x.size() != ghost_orig_idx.size()) {
    std::cerr << "Warning: Inconsistent ghost metadata sizes. Aborting open."
              << std::endl;
    return mesh;
  }

  // Rebuild vertex list: base vertices + ghost vertices appended (use
  // explicitly stored ghost coordinates)
  std::vector<Point<FloatType, 2>> verts_with_ghosts = mesh.getVertexes();
  verts_with_ghosts.reserve(verts_with_ghosts.size() + ghost_x.size());
  for (size_t i = 0; i < ghost_x.size(); ++i) {
    verts_with_ghosts.emplace_back(
        static_cast<FloatType>(ghost_x[i]), static_cast<FloatType>(ghost_y[i]));
  }

  // Rebuild cell->vertex compressed map from stored cell tags
  const auto& cell_tags = mesh.getMeshTags().tags[MeshType::CellEnty];
  const auto it_data = cell_tags.find("CellToVtxMap_with_ghosts_data");
  const auto it_idx = cell_tags.find("CellToVtxMap_with_ghosts_indices");

  if (it_data == cell_tags.end() || it_idx == cell_tags.end()) {
    std::cerr << "Warning: Original compressed cell->vertex map tags not "
                 "found. Cannot reconstruct original connectivity."
              << std::endl;
    return mesh;
  }

  const std::vector<IndexType> cdata = it_data->second;
  const std::vector<IndexType> cindices = it_idx->second;

  // Build compressed CrsMap using the preserved arrays
  datastructure::CrsMap<IndexType, IndexType> original_crs(cdata, cindices);

  // Prepare tags for the reopened mesh: copy existing tags but remove the
  // special preservation entries so the reopened mesh resembles the original
  MeshTag<2, IndexType> tags = mesh.getMeshTags();
  // erase the preservation arrays from cell-dimension tags if present
  auto& cell_tag_table = tags.tags[MeshType::CellEnty];
  cell_tag_table.erase("CellToVtxMap_with_ghosts_data");
  cell_tag_table.erase("CellToVtxMap_with_ghosts_indices");

  // Build vertex Index tag: base vertices [0..base_num_vertices-1], then
  // append GhostVertexOriginalIndices for the ghost vertices
  std::vector<IndexType> vtx_index_tag;
  vtx_index_tag.reserve(verts_with_ghosts.size());
  for (IndexType i = 0; i < base_num_vertices; ++i) {
    vtx_index_tag.push_back(i);
  }
  for (size_t i = 0; i < ghost_orig_idx.size(); ++i) {
    vtx_index_tag.push_back(ghost_orig_idx[i]);
  }
  tags.tags[MeshType::VtxEnty]["Index"] = std::move(vtx_index_tag);

  // Update metadata:
  auto metadata_new = mesh.getMetadata();
  // No more need to store ghost coordintates, as they are saved in vertices
  // list
  metadata_new.doubles.erase("GhostVertices_x");
  metadata_new.doubles.erase("GhostVertices_y");
  metadata_new.ints.erase("GhostVertexOriginalIndices");
  metadata_new.ints["NumVertices"] = {base_num_vertices};
  // Number of periodic ghost vertices is the size of the original-index map
  metadata_new.ints["NumPeriodicGhosts"] = {
      static_cast<IndexType>(ghost_orig_idx.size())};
  // Mark the mesh as reopened (not closed)
  metadata_new.ints["MeshPeriodicTopologyClosed"] = {0};

  // Construct the reopened mesh using the original compressed map and the
  // vertices including ghosts
  Mesh2D<FloatType, IndexType> out_mesh(
      verts_with_ghosts,
      original_crs,  // compressed map contains original ghost indices
      tags);

  out_mesh.getMetadata() = std::move(metadata_new);
  return out_mesh;
}

template Mesh2D<double, int32_t> openPeriodicTopology<double, int32_t>(
    const Mesh2D<double, int32_t>&);

// Helper function to get cell vertices including ghost vertices for periodic
// meshes
template <typename FloatType, typename IndexType>
std::vector<Point<FloatType, 2>> getCellVertexesPeriodic(
    const Mesh2D<FloatType, IndexType>& mesh, IndexType cell_id) {
  using MeshT = Mesh2D<FloatType, IndexType>;
  const auto& md = mesh.getMetadata();
  const auto& cell_tags = mesh.getMeshTags().tags[MeshT::CellEnty];

  // Check if we have periodic mesh with ghost metadata
  bool has_md_connectivity =
      md.ints.contains("CellToVtxMap_with_ghosts_data") &&
      md.ints.contains("CellToVtxMap_with_ghosts_indices");
  bool has_tag_connectivity =
      cell_tags.contains("CellToVtxMap_with_ghosts_data") &&
      cell_tags.contains("CellToVtxMap_with_ghosts_indices");

  if ((has_md_connectivity || has_tag_connectivity) &&
      md.doubles.contains("GhostVertices_x") &&
      md.doubles.contains("GhostVertices_y") &&
      md.ints.contains("NumVertices")) {
    // Get CRS arrays, preferring metadata; fallback to cell tags
    const auto& cdata = has_md_connectivity
                            ? md.ints.at("CellToVtxMap_with_ghosts_data")
                            : cell_tags.at("CellToVtxMap_with_ghosts_data");
    const auto& cindices =
        has_md_connectivity ? md.ints.at("CellToVtxMap_with_ghosts_indices")
                            : cell_tags.at("CellToVtxMap_with_ghosts_indices");

    // Extract vertex IDs for this cell
    const IndexType start_idx = cindices[cell_id];
    const IndexType end_idx = cindices[cell_id + 1];
    const IndexType nvtxs_cell = end_idx - start_idx;

    // Get base vertex count
    const IndexType base_n = md.ints.at("NumVertices").front();

    // Get vertex sources
    const auto& base_verts = mesh.getVertexes();
    const auto& ghost_x = md.doubles.at("GhostVertices_x");
    const auto& ghost_y = md.doubles.at("GhostVertices_y");

    // Build result vector
    std::vector<Point<FloatType, 2>> vertices;
    vertices.reserve(nvtxs_cell);

    for (IndexType loc_id = 0; loc_id < nvtxs_cell; ++loc_id) {
      const IndexType vtx_id = cdata[start_idx + loc_id];
      if (vtx_id < base_n) {
        // Base vertex
        vertices.push_back(base_verts[vtx_id]);
      } else {
        // Ghost vertex
        const IndexType ghost_idx = vtx_id - base_n;
        Point<FloatType, 2> ghost_pt;
        ghost_pt[0] = static_cast<FloatType>(ghost_x[ghost_idx]);
        ghost_pt[1] = static_cast<FloatType>(ghost_y[ghost_idx]);
        vertices.push_back(ghost_pt);
      }
    }

    return vertices;
  } else {
    // Fallback for non-periodic meshes or missing ghost metadata
    const auto& cell_to_vtxs = mesh.getCellToVtxMap()[cell_id];
    const auto& base_verts = mesh.getVertexes();

    std::vector<Point<FloatType, 2>> vertices;
    vertices.reserve(cell_to_vtxs.size());

    for (const auto vtx_id : cell_to_vtxs) {
      vertices.push_back(base_verts[vtx_id]);
    }

    return vertices;
  }
}

template std::vector<Point<double, 2>> getCellVertexesPeriodic<double, int32_t>(
    const Mesh2D<double, int32_t>&, int32_t);

}  // namespace mesh2d

}  // namespace geometry
}  // namespace vulpes
