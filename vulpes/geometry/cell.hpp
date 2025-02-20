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

#ifndef VULPES_GEOMETRY_CELL_HPP_
#define VULPES_GEOMETRY_CELL_HPP_

#include <set>
#include <unordered_map>
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType>
class Cell2D {
 public:
  Cell2D() = default;
  template <typename IndexType>
  Cell2D(
      const Mesh2D<FloatType, IndexType>& mesh,
      IndexType cell_id,
      bool compute_normals = false) {
    const auto cell_to_vtxs = mesh.getCellToVtxMap()[cell_id];
    m_vtxs.resize(2, cell_to_vtxs.size());
    for (int64_t loc_id = 0; loc_id < m_vtxs.cols(); ++loc_id) {
      m_vtxs.col(loc_id) = mesh.getVertexes()[cell_to_vtxs[loc_id]];
    }
    computeBbox();
    if (compute_normals) {
      computeNormals();
    }
  }
  void computeBbox() {
    m_bbox.col(0) = m_vtxs.rowwise().minCoeff();
    m_bbox.col(1) = m_vtxs.rowwise().maxCoeff();
  }
  void computeNormals() {
    m_normals.resize(m_vtxs.rows(), m_vtxs.cols());
    const int64_t nvtxs = m_vtxs.cols();
    for (int64_t i = 0; i < nvtxs; ++i) {
      Eigen::Vector<FloatType, 2> v12 =
          m_vtxs.col(i) - m_vtxs.col((i + 1) % nvtxs);
      m_normals(0, i) = -v12(1);
      m_normals(1, i) = v12(0);
    }
  }

  const auto& vtxs() const { return m_vtxs; }
  auto& vtxs() { return m_vtxs; }
  const auto& bbox() const { return m_bbox; }
  const auto& normals() const { return m_normals; }
  int64_t nfaces() const { return m_vtxs.cols(); }

 protected:
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> m_vtxs;
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> m_normals;
  Eigen::Matrix<FloatType, 2, 2> m_bbox;
};

template <typename FloatType, typename IndexType>
class Cell3D {
 public:
  Cell3D(
      const datastructure::CrsMapUncompressed<IndexType>& faces,
      const std::vector<Point<FloatType, 3>>& coords,
      bool compute_normals = false,
      bool build_local_maps = true,
      bool build_inverse_maps = true,
      bool find_edges_to_compute = true)
      : m_faces(faces.template compress<IndexType>()) {
    m_vtxs.resize(3, coords.size());
    for (std::size_t i = 0; i < coords.size(); ++i) {
      m_vtxs.col(i) = coords[i];
    }
    init(
        compute_normals, build_local_maps, build_inverse_maps,
        find_edges_to_compute);
  }

  Cell3D(
      const Mesh3D<FloatType, IndexType>& mesh,
      IndexType cell_id,
      bool compute_normals = false,
      bool build_local_maps = true,
      bool build_inverse_maps = true,
      bool find_edges_to_compute = true) {
    // copy coordinates
    std::unordered_map<IndexType, IndexType> vtx_global_to_local;
    std::size_t nvtxs = 0;
    m_vtxs.resize(3, mesh.getCellToVtxMap()[cell_id].size());
    for (const auto vtx_id : mesh.getCellToVtxMap()[cell_id]) {
      vtx_global_to_local[vtx_id] = nvtxs;
      m_vtxs.col(nvtxs++) = mesh.getVertexes()[vtx_id];
    }
    // copy faces
    datastructure::CrsMapUncompressed<IndexType> uncompressed_faces;
    for (const auto face_id : mesh.getCellToFacetMap()[cell_id]) {
      uncompressed_faces.push_back({});
      for (const auto vtx_id : mesh.getFacetToVtxMap()[face_id]) {
        uncompressed_faces[uncompressed_faces.size() - 1].push_back(
            vtx_global_to_local[vtx_id]);
      }
    }
    m_faces = uncompressed_faces.template compress<IndexType>();
    //
    init(
        compute_normals, build_local_maps, build_inverse_maps,
        find_edges_to_compute);
  }

  void computeBbox() {
    m_bbox.col(0) = m_vtxs.rowwise().minCoeff();
    m_bbox.col(1) = m_vtxs.rowwise().maxCoeff();
  }

  void init(
      bool compute_normals,
      bool build_local_maps,
      bool build_inverse_maps,
      bool find_edges_to_compute) {
    computeBbox();
    if (compute_normals) {
      computeNormals();
    }
    if (build_local_maps) {
      buildEdgeToFace();
    }
    if (build_inverse_maps) {
      buildInverseMaps();
    }
    if (find_edges_to_compute) {
      findEdgesToCompute();
    }
  }

  void computeNormals() {
    m_normals.resize(3, m_faces.size());
    const std::size_t nfaces = m_faces.size();
    for (std::size_t fi = 0; fi < nfaces; ++fi) {
      const auto p1 = m_vtxs.col(m_faces[fi][0]);
      const auto p2 = m_vtxs.col(m_faces[fi][1]);
      const auto p3 = m_vtxs.col(m_faces[fi][2]);

      const Point<FloatType, 3> v1 = p2 - p1;
      const Point<FloatType, 3> v2 = p3 - p1;

      const Point<FloatType, 3> normal_vector = v1.cross(v2);
      m_normals.col(fi) = normal_vector;

#ifndef NDEBUG
      // compare with SVD
      Eigen::Vector<FloatType, 3> centroid = m_vtxs.rowwise().mean();
      Eigen::Matrix<FloatType, 3, -1> centered_vtxs =
          m_vtxs.colwise() - centroid;
      Eigen::JacobiSVD<decltype(centered_vtxs)> svd(
          centered_vtxs, Eigen::ComputeThinU | Eigen::ComputeThinV);
      Eigen::Vector<FloatType, 3> normal = svd.matrixV().col(2).normalized();

      assert((m_normals.col(fi).normalized() - normal).norm() < 1e-12);
#endif
    }
  }

  const auto& vtxs() const { return m_vtxs; }
  auto& vtxs() { return m_vtxs; }
  const auto& faces() const { return m_faces; }
  int64_t nfaces() const { return m_faces.size(); }
  const auto& edges() const {
    assert(m_local_map_built);
    return m_edges;
  }
  const auto& getEdgeToFaces() const {
    assert(m_local_map_built);
    return m_edges_to_faces;
  }
  const auto& getFaceCenterIdx() const {
    assert(m_edges_to_compute_built);
    return m_face_xF_idx;
  }
  const auto& getEdgesToCompute() const {
    assert(m_edges_to_compute_built);
    return m_edges_to_compute;
  }
  const auto& getVtxToFace() const {
    assert(m_inverse_map_built);
    return m_vtx_to_faces;
  }
  const auto& bbox() const { return m_bbox; }

 protected:
  void buildEdgeToFace();
  void buildInverseMaps();
  void findEdgesToCompute();

  bool m_local_map_built = false;
  bool m_inverse_map_built = false;
  bool m_edges_to_compute_built = false;

  // list of indices defining a face (order must point towards outer normal)
  datastructure::CrsMap<IndexType, IndexType> m_faces;
  // pairs of indices defining and edge
  std::vector<std::array<IndexType, 2>> m_edges;
  // list of physical coordinates
  Eigen::Matrix<FloatType, 3, -1> m_vtxs;
  Eigen::Matrix<FloatType, 3, 2> m_bbox;
  Eigen::Matrix<FloatType, 3, -1> m_normals;
  // map each edge to the two faces (indexes) to which the edge belongs to
  // the order is important, because the two edges are traversed in opposed
  // ways in order to point towards the outer normal, the first face is the
  // one where the edges are traversed in increasing order of the indices
  std::vector<std::array<IndexType, 2>> m_edges_to_faces;
  // origin of the coordinates system for each face as the index of a vertex
  std::vector<IndexType> m_face_xF_idx;
  // list of indices of the edges that necessitates the integrals to be computed
  std::vector<IndexType> m_edges_to_compute;

  datastructure::CrsMap<IndexType, IndexType> m_vtx_to_faces;
  datastructure::CrsMap<IndexType, IndexType> m_vtx_to_edge;
  datastructure::CrsMap<IndexType, IndexType> m_face_to_edge;
};

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::buildInverseMaps() {
  if (m_inverse_map_built) {
    return;
  }
  buildEdgeToFace();
  datastructure::CrsMapUncompressed<IndexType> uncompressed_vtx_to_faces;
  uncompressed_vtx_to_faces.resize(m_vtxs.cols());
  for (IndexType face_id = 0; face_id < m_faces.size(); ++face_id) {
    for (IndexType vtx_id : m_faces[face_id]) {
      uncompressed_vtx_to_faces[vtx_id].push_back(face_id);
    }
  }
  m_vtx_to_faces = uncompressed_vtx_to_faces.template compress<IndexType>();
  //
  datastructure::CrsMapUncompressed<IndexType> uncompressed_vtx_to_edge;
  uncompressed_vtx_to_edge.resize(m_vtxs.cols());
  for (size_t edge_id = 0; edge_id < m_edges.size(); ++edge_id) {
    for (IndexType vtx_id : m_edges[edge_id]) {
      uncompressed_vtx_to_edge[vtx_id].push_back(edge_id);
    }
  }
  m_vtx_to_edge = uncompressed_vtx_to_edge.template compress<IndexType>();
  //
  datastructure::CrsMapUncompressed<IndexType> uncompressed_face_to_edge;
  uncompressed_face_to_edge.resize(m_faces.size());
  for (size_t edge_id = 0; edge_id < m_edges.size(); ++edge_id) {
    for (IndexType face_id : m_edges_to_faces[edge_id]) {
      uncompressed_face_to_edge[face_id].push_back(edge_id);
    }
  }
  m_face_to_edge = uncompressed_face_to_edge.template compress<IndexType>();
  m_inverse_map_built = true;
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::buildEdgeToFace() {
  if (m_local_map_built) {
    return;
  }
  // edges_to_faces
  std::vector<std::tuple<std::array<IndexType, 2>, IndexType, bool>>
      face_edge_flat_map;
  for (IndexType fi = 0; fi < m_faces.size(); ++fi) {
    for (IndexType i = 0; i < m_faces[fi].size(); ++i) {
      size_t i1 = (i + 1) % m_faces[fi].size();
      bool ordered = false;
      if (m_faces[fi][i] < m_faces[fi][i1]) {
        m_edges.push_back({m_faces[fi][i], m_faces[fi][i1]});
        ordered = true;
      } else {
        m_edges.push_back({m_faces[fi][i1], m_faces[fi][i]});
        ordered = false;
      }
      face_edge_flat_map.push_back({m_edges.back(), fi, ordered});
    }
  }

  std::set<std::array<IndexType, 2>> edges_unq(m_edges.begin(), m_edges.end());
  m_edges.assign(edges_unq.begin(), edges_unq.end());

  m_edges_to_faces.resize(
      m_edges.size(), std::array<IndexType, 2>{IndexType(-1), IndexType(-1)});
  for (size_t i = 0; i < face_edge_flat_map.size(); ++i) {
    size_t edge_idx = 0;
    while (m_edges[edge_idx] != std::get<0>(face_edge_flat_map[i])) {
      edge_idx++;
    }
    const bool ordered = std::get<2>(face_edge_flat_map[i]);
    m_edges_to_faces[edge_idx][1 - static_cast<int>(ordered)] =
        std::get<1>(face_edge_flat_map[i]);
  }
  m_local_map_built = true;
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::findEdgesToCompute() {
  if (m_edges_to_compute_built) {
    return;
  }
  buildInverseMaps();
  // we have to find the center for each face, keep track of which faces have
  // been set
  std::vector<bool> face_mask(m_faces.size(), true);
  IndexType remaining_faces = m_faces.size();
  m_face_xF_idx.resize(m_faces.size(), -1);
  // buffer to count how many faces are attached to each vertex
  std::vector<int32_t> vtx_edges_count(m_vtxs.cols());
  // at each iteration we pick a new center xF for some faces as the vertex of
  // the polyhedron that has more edges (still) attached to it
  // status 2 (undecided), status 1 (must compute), status 0 (do not compute)
  // this heuristic may not give the best outcome but should reduce
  // significantly the cost of the quadrature-free algo using the procedure of
  // "Quadrature-free polytopic discontinuous Galerkin methods for transport
  // problems" TJ Radley, P Houston, ME Hubbard
  std::vector<int8_t> edges_to_compute_status(m_edges.size(), 2);
  while (remaining_faces) {
    std::fill(vtx_edges_count.begin(), vtx_edges_count.end(), 0);
    for (size_t ei = 0; ei < m_edges.size(); ++ei) {
      vtx_edges_count[m_edges[ei][0]] += edges_to_compute_status[ei] / 2;
      vtx_edges_count[m_edges[ei][1]] += edges_to_compute_status[ei] / 2;
    }
    // find the vertex with most (undecided) edges attached
    const auto max_it =
        std::max_element(vtx_edges_count.begin(), vtx_edges_count.end());
    // all edges are assigned, nothing left to do
    if (*max_it == 0) {
      // give a default center to the unassigned faces
      for (size_t i = 0; i < m_face_xF_idx.size(); ++i) {
        if (m_face_xF_idx[i] == static_cast<IndexType>(-1)) {
          m_face_xF_idx[i] = m_faces[i][0];
        }
      }
      break;
    }
    const size_t idx = std::distance(vtx_edges_count.begin(), max_it);
    assert(idx < vtx_edges_count.size());
    // remove from the edges_to_compute the edges that have this vertex as an
    // end
    for (IndexType fi : m_vtx_to_faces[idx]) {
      // update center only if not set yet
      m_face_xF_idx[fi] =
          (m_face_xF_idx[fi] == static_cast<IndexType>(-1)) * idx;
      remaining_faces -= face_mask[fi];
      face_mask[fi] = false;
    }
    // update edge status
    // - if idx \in edge_id and undecided -> may not compute (status 0)
    for (IndexType edge_id : m_vtx_to_edge[idx]) {
      edges_to_compute_status[edge_id] = edges_to_compute_status[edge_id] % 2;
    }
    // - else if idx \in face and undecided -> must compute (status 1)
    for (IndexType face_id : m_vtx_to_faces[idx]) {
      for (IndexType edge_id : m_face_to_edge[face_id]) {
        const auto status = edges_to_compute_status[edge_id];
        edges_to_compute_status[edge_id] =
            (status & int8_t(1)) + (status >> int8_t(1));
      }
    }
  }
  for (std::size_t ei = 0; ei < edges_to_compute_status.size(); ++ei) {
    assert(edges_to_compute_status[ei] != 2);
    if (edges_to_compute_status[ei]) {
      m_edges_to_compute.push_back(ei);
    }
  }
  m_edges_to_compute_built = true;
}

template <
    std::size_t Dim,
    typename FloatType,
    typename IndexType,
    typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using Cell = std::
    conditional_t<Dim == 2, Cell2D<FloatType>, Cell3D<FloatType, IndexType>>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_CELL_HPP_
