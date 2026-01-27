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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/geometry/cell.hpp"

#include <algorithm>
#include <limits>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace vulpes {
namespace geometry {

namespace internal {
static inline CellInitOptionsType normalizeCellFlags(
    CellInitOptionsType cell_init_options) {
  if (cell_init_options & CellInitInscribedDiameter) {
    cell_init_options |= CellInitNormals;
    cell_init_options |= CellInitBarycenter;
  }
  return cell_init_options;
}
}  // namespace internal

template <typename FloatType, typename IndexType>
Cell2D<FloatType, IndexType>::Cell2D(
    const Mesh2D<FloatType, IndexType>& mesh,
    IndexType cell_id,
    CellInitOptionsType cell_init_options) {
  // Handle periodic meshes with ghost vertices
  if (mesh2d::isPeriodic(mesh)) {
    const auto vertices = mesh2d::getCellVertexesPeriodic(mesh, cell_id);
    m_vtxs.resize(2, vertices.size());
    for (Eigen::Index loc_id = 0; loc_id < m_vtxs.cols(); ++loc_id) {
      m_vtxs.col(loc_id) = vertices[loc_id];
    }
  } else {
    // Standard mesh without periodic topology
    const auto cell_to_vtxs = mesh.getCellToVtxMap()[cell_id];
    m_vtxs.resize(2, cell_to_vtxs.size());
    for (Eigen::Index loc_id = 0; loc_id < m_vtxs.cols(); ++loc_id) {
      m_vtxs.col(loc_id) = mesh.getVertexes()[cell_to_vtxs[loc_id]];
    }
  }
  init(cell_init_options);
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::computeNormals() {
  m_normals.resize(m_vtxs.rows(), m_vtxs.cols());
  const Eigen::Index nvtxs = m_vtxs.cols();
  for (Eigen::Index i = 0; i < nvtxs; ++i) {
    const auto in = (i + 1) % nvtxs;
    m_normals(0, i) = m_vtxs(1, in) - m_vtxs(1, i);
    m_normals(1, i) = m_vtxs(0, i) - m_vtxs(0, in);
  }
  m_normals.colwise().normalize();
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::init(CellInitOptionsType cell_init_options) {
  cell_init_options = internal::normalizeCellFlags(cell_init_options);
  if (cell_init_options & CellInitBBox) {
    computeBbox();
  }
  if (cell_init_options & CellInitNormals) {
    computeNormals();
  }
  if (cell_init_options & CellInitDiameter) {
    computeCellDiameter();
  }
  if (cell_init_options & (CellInitMeasure | CellInitBarycenter)) {
    computeMeasure((cell_init_options & CellInitBarycenter));
  }
  if (cell_init_options & CellInitFaceDiameter) {
    computeFaceDiameter();
  }
  if (cell_init_options & CellInitFaceKb) {
    computeFaceKb();
  }
  if (cell_init_options & CellInitInscribedDiameter) {
    computeInscribedDiameter();
  }
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::computeCellDiameter() {
  for (Eigen::Index i = 0; i < m_vtxs.cols(); ++i) {
    for (Eigen::Index j = 0; j < i; ++j) {
      const FloatType dij = (m_vtxs.col(i) - m_vtxs.col(j)).squaredNorm();
      m_diameter = std::max(m_diameter, dij);
    }
  }
  m_diameter = std::sqrt(m_diameter);
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::computeInscribedDiameter() {
  // We assume the barycenter is the center of the inscribed circonference
  FloatType min_radius = std::numeric_limits<FloatType>::max();

  // find minimal distance of face line from barycenter
  for (IndexType i = 0; i < nfaces(); i++) {
    const auto n = m_normals.col(i);
    const auto AP = m_barycenter - m_vtxs.col(i);
    const FloatType signed_area = n.dot(AP);  // of face[i] - AP parallelogram
    const FloatType dist2 = signed_area * signed_area / n.squaredNorm();
    min_radius = std::min(min_radius, dist2);
  }
  m_inscribed_diameter = 2 * std::sqrt(min_radius);
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::computeFaceDiameter() {
  if (m_face_measures.size()) {
    m_face_diameter = m_face_measures;
  } else {
    m_face_diameter.resize(m_vtxs.rows());
    const Eigen::Index nvtxs = m_vtxs.cols();
    for (Eigen::Index i = 0; i < nvtxs; ++i) {
      m_face_diameter(i) = (m_vtxs.col(i) - m_vtxs.col((i + 1) % nvtxs)).norm();
    }
  }
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::computeFaceKb() {
  const Eigen::Index nvtxs = m_vtxs.cols();
  m_face_kb = Eigen::Vector<FloatType, -1>::Zero(nvtxs);
  for (Eigen::Index fi = 0; fi < nvtxs; ++fi) {
    const Point<FloatType, 2> p1 = m_vtxs.col(fi);
    const Point<FloatType, 2> p2 = m_vtxs.col((fi + 1) % nvtxs);
    for (Eigen::Index vi = 1; vi < nvtxs - 1; ++vi) {
      const Point<FloatType, 2> p3 = m_vtxs.col((fi + vi + 1) % nvtxs);
      const FloatType simplex_area =
          0.5 * std::abs(
                    p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) +
                    p3[0] * (p1[1] - p2[1]));
      m_face_kb(fi) = std::max(m_face_kb(fi), simplex_area);
    }
  }
}

template <typename FloatType, typename IndexType>
void Cell2D<FloatType, IndexType>::computeMeasure(bool compute_barycenter) {
  const auto [area_ints, edges_ints] =
      qfree::integrateMonomialsQFree2D<true, FloatType, IndexType>(
          *this, IndexType(compute_barycenter));
  m_measure = area_ints(0, 0);
  assert(m_measure > 0);
  m_face_measures.resize(m_vtxs.cols());
  for (IndexType i = 0; i < m_vtxs.cols(); ++i) {
    m_face_measures[i] = edges_ints(0, 0, i);
    assert(m_face_measures[i] > 0);
  }
  m_frontier_measure = m_face_measures.sum();
  if (compute_barycenter) {
    m_barycenter[0] = area_ints(1, 0) / m_measure;
    m_barycenter[1] = area_ints(0, 1) / m_measure;
  }
}

template <typename FloatType, typename IndexType>
Cell3D<FloatType, IndexType>::Cell3D(
    const datastructure::CrsMapUncompressed<IndexType>& faces,
    const std::vector<Point<FloatType, 3>>& coords,
    CellInitOptionsType cell_init_options)
    : m_faces(faces.template compress<IndexType>()) {
  m_vtxs.resize(3, coords.size());
  for (std::size_t i = 0; i < coords.size(); ++i) {
    m_vtxs.col(i) = coords[i];
  }
  init(cell_init_options);
}

template <typename FloatType, typename IndexType>
Cell3D<FloatType, IndexType>::Cell3D(
    const Mesh3D<FloatType, IndexType>& mesh,
    IndexType cell_id,
    CellInitOptionsType cell_init_options) {
  // copy coordinates
  boost::unordered_flat_map<IndexType, IndexType> vtx_global_to_local;
  std::size_t nvtxs = 0;
  m_vtxs.resize(3, mesh.getCellToVtxMap()[cell_id].size());
  for (const auto vtx_id : mesh.getCellToVtxMap()[cell_id]) {
    vtx_global_to_local[vtx_id] = nvtxs;
    m_vtxs.col(nvtxs) = mesh.getVertexes()[vtx_id];
    nvtxs++;
  }
  // copy faces
  if (cell_init_options &
      (CellInitInscribedDiameter | CellInitBarycenter | CellInitMeasure |
       CellInitNormals | CellInitFaceDiameter | CellInitFaceKb |
       CellInitEdgeToCompute | CellInitInverseMaps | CellInitLocalMaps)) {
    cell_init_options |= CellInitFaces;
  }
  if (cell_init_options & CellInitFaces) {
    datastructure::CrsMapUncompressed<IndexType> uncompressed_faces;
    for (const auto face_id : mesh.getCellToFacetMap()[cell_id]) {
      const auto fw_cell = mesh.getFacetToCellMap()[face_id][0];
      const auto vtx_begin = mesh.getFacetToVtxMap()[face_id].begin();
      const auto vtx_end = mesh.getFacetToVtxMap()[face_id].end();
      if (fw_cell == cell_id) {
        uncompressed_faces.emplace_back(vtx_begin, vtx_end);
      } else {
        uncompressed_faces.emplace_back(vtx_end, vtx_begin);
      }
      auto& last_face = uncompressed_faces[uncompressed_faces.size() - 1];
      for (auto it = last_face.begin(); it < last_face.end(); ++it) {
        *it = vtx_global_to_local[*it];
      }
    }
    m_faces = uncompressed_faces.template compress<IndexType>();
  }
  //
  init(cell_init_options);
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::init(CellInitOptionsType cell_init_options) {
  cell_init_options = internal::normalizeCellFlags(cell_init_options);
  if (cell_init_options & (CellInitMeasure | CellInitBarycenter)) {
    cell_init_options |= CellInitLocalMaps;
  }
  //
  if (cell_init_options & CellInitFaceKb) {
    cell_init_options |= CellInitNormals;
  }
  if (cell_init_options & CellInitBBox) {
    computeBbox();
  }
  if (cell_init_options & CellInitNormals) {
    computeNormals();
  }
  if (cell_init_options & CellInitLocalMaps) {
    buildEdgeToFace();
  }
  if (cell_init_options & CellInitInverseMaps) {
    buildInverseMaps();
  }
  if (cell_init_options & CellInitEdgeToCompute) {
    findEdgesToCompute();
  }
  if (cell_init_options & CellInitDiameter) {
    computeCellDiameter();
  }
  if (cell_init_options & (CellInitMeasure | CellInitBarycenter)) {
    computeMeasure(cell_init_options & CellInitBarycenter);
  }
  if (cell_init_options & CellInitFaceDiameter) {
    computeFaceDiameter();
  }
  if (cell_init_options & CellInitFaceKb) {
    computeFaceKb();
  }
  if (cell_init_options & CellInitInscribedDiameter) {
    computeInscribedDiameter();
  }
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::computeCellDiameter() {
  for (Eigen::Index i = 0; i < m_vtxs.cols(); ++i) {
    for (Eigen::Index j = 0; j < i; ++j) {
      const FloatType dij = (m_vtxs.col(i) - m_vtxs.col(j)).squaredNorm();
      m_diameter = std::max(m_diameter, dij);
    }
  }
  m_diameter = std::sqrt(m_diameter);
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::computeInscribedDiameter() {
  // We assume the barycenter is the center of the inscribed circle
  // That's an approximation!
  // ATTENTION: This method works if the cell is convex

  FloatType min_radius = std::numeric_limits<FloatType>::max();
  for (IndexType fid = 0; fid < nfaces(); fid++) {
    // We need to compute the barycenter-face distance for each face
    // The facet defines a plane a*x+b*y+c*z+d=0
    const Point<FloatType, 3> abc = m_normals.col(fid).normalized();
    const FloatType d = -abc.dot(m_vtxs.col(m_faces[fid][0]));
    const FloatType distance = std::abs(abc.dot(m_barycenter) + d);
    min_radius = std::min(min_radius, distance);
  }
  m_inscribed_diameter = 2 * min_radius;
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::computeMeasure(bool compute_barycenter) {
  const auto [vol_ints, faces_ints] =
      qfree::integrateMonomialsQFree3D<true, false, FloatType, IndexType>(
          *this, IndexType(compute_barycenter));
  m_measure = vol_ints(0, 0, 0);
  assert(m_measure > 0);
  m_face_measures.resize(nfaces());
  for (Eigen::Index i = 0; i < nfaces(); ++i) {
    m_face_measures[i] = faces_ints(0, 0, 0, i);
    assert(m_face_measures[i] > 0);
  }
  m_frontier_measure = m_face_measures.sum();
  if (compute_barycenter) {
    m_barycenter[0] = vol_ints(1, 0, 0) / m_measure;
    m_barycenter[1] = vol_ints(0, 1, 0) / m_measure;
    m_barycenter[2] = vol_ints(0, 0, 1) / m_measure;
  }
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::computeNormals() {
  m_normals.resize(3, m_faces.size());
  m_normals.setZero();
  const std::size_t nfaces = m_faces.size();
  for (std::size_t fi = 0; fi < nfaces; ++fi) {
    vmath::newellNormal(
        m_vtxs.data(), m_faces[fi].data(), m_faces[fi].size(),
        &m_normals(0, fi));

#ifndef NDEBUG
    // compare with SVD
    Eigen::Map<const Eigen::Vector<IndexType, -1>> face_ids(
        m_faces[fi].data(), m_faces[fi].size());
    const Eigen::Matrix<FloatType, 3, -1> face_vtxs =
        m_vtxs(Eigen::placeholders::all, face_ids);
    Eigen::Vector<FloatType, 3> centroid = face_vtxs.rowwise().mean();
    Eigen::Matrix<FloatType, 3, -1> centered_vtxs =
        face_vtxs.colwise() - centroid;
    Eigen::JacobiSVD<decltype(centered_vtxs)> svd(
        centered_vtxs, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::Vector<FloatType, 3> normal_svd = svd.matrixU().col(2).normalized();
    Eigen::Vector<FloatType, 3> normal = m_normals.col(fi);

    const double min_norm =
        std::min((normal_svd - normal).norm(), (normal_svd + normal).norm());
    // RMSE of least square fit
    const auto nvtxs = m_faces[fi].size();
    assert(svd.singularValues()(2) / std::sqrt(nvtxs) < 1e-6);
    assert(min_norm < 1e-4);
#endif
  }
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::computeFaceDiameter() {
  m_face_diameter = decltype(m_face_diameter)::Zero(nfaces());
  for (IndexType fi = 0; fi < m_faces.size(); ++fi) {
    for (IndexType i = 0; i < m_faces[fi].size(); ++i) {
      const Point<FloatType, 3> p0 = m_vtxs.col(m_faces[fi][i]);
      for (IndexType j = i + 1; j < m_faces[fi].size(); ++j) {
        const FloatType d = (p0 - m_vtxs.col(m_faces[fi][j])).squaredNorm();
        m_face_diameter(fi) = std::max(m_face_diameter(fi), d);
      }
      m_face_diameter(fi) = std::sqrt(m_face_diameter(fi));
    }
  }
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::computeFaceKb() {
  // TODO: the following is wrong if the cell is concave
  m_face_kb = decltype(m_face_kb)::Zero(nfaces());
  for (IndexType fi = 0; fi < m_faces.size(); ++fi) {
    // maximum distance between this face and any vertex
    FloatType max_dist = 0.0;
    // find the plane as equation ax + by + cz + d = 0
    const Point<FloatType, 3> abc = m_normals.col(fi);
    const FloatType d = -abc.dot(m_vtxs.col(m_faces[fi][0]));
    for (IndexType vi = 0; vi < m_vtxs.cols(); ++vi) {
      const auto dist = std::abs(abc.dot(m_vtxs.col(vi)) + d);
      max_dist = std::max(max_dist, dist);
    }
    assert((m_diameter == 0) || (max_dist <= m_diameter * (1.0 + 1e-12)));
    // maximum triangle area in the face
    FloatType max_tria_area = 0.0;
    const auto nvtxs = m_faces[fi].size();
    for (Eigen::Index i = 0; i < nvtxs; ++i) {
      const Point<FloatType, 3> p1 = m_vtxs.col(m_faces[fi][i]);
      for (Eigen::Index j = i + 1; j < nvtxs; ++j) {
        const Point<FloatType, 3> v1 = m_vtxs.col(m_faces[fi][j]) - p1;
        for (Eigen::Index k = j + 1; k < nvtxs; ++k) {
          const Point<FloatType, 3> v2 = m_vtxs.col(m_faces[fi][k]) - p1;
          const FloatType area = 0.25 * v1.cross(v2).squaredNorm();
          max_tria_area = std::max(max_tria_area, area);
        }
      }
    }
    max_tria_area = std::sqrt(max_tria_area);
    assert(
        (m_face_measures.size() == 0) ||
        (max_tria_area <= m_face_measures(fi) * (1.0 + 1e-10)));
    // simplex area
    m_face_kb(fi) = max_dist * max_tria_area / 3.0;
  }
}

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
  using EdgeType = std::array<IndexType, 2>;
  // tuple with edge, face id, edge is ordered
  using EdgeFaceidOrdered = std::tuple<EdgeType, IndexType, bool>;
  std::vector<EdgeFaceidOrdered> face_edge_flat_map;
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

  std::set<EdgeType> edges_unq(m_edges.begin(), m_edges.end());
  m_edges.assign(edges_unq.begin(), edges_unq.end());

  m_edges_to_faces.resize(m_edges.size(), {IndexType(-1), IndexType(-1)});
  for (size_t i = 0; i < face_edge_flat_map.size(); ++i) {
    size_t edge_idx = 0;
    while (m_edges[edge_idx] != std::get<0>(face_edge_flat_map[i])) {
      edge_idx++;
    }
    const bool ordered = std::get<2>(face_edge_flat_map[i]);
    m_edges_to_faces[edge_idx][1 - static_cast<int>(ordered)] =
        std::get<1>(face_edge_flat_map[i]);
  }
#ifndef NDEBUG
  for (const auto& edge : m_edges_to_faces) {
    assert(edge[0] != IndexType(-1));
    assert(edge[1] != IndexType(-1));
  }
#endif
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

template class Cell2D<double, int32_t>;
template class Cell3D<double, int32_t>;

// TODO: to allow these need compatible simplexification
// template class Cell2D<double, uint32_t>;
// template class Cell2D<double, int64_t>;
// template class Cell2D<double, uint64_t>;
// template class Cell3D<double, uint32_t>;
// template class Cell3D<double, int64_t>;
// template class Cell3D<double, uint64_t>;

}  // namespace geometry
}  // namespace vulpes
