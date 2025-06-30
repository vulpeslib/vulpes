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

#include <algorithm>
#include <set>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/traits.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {

// forward declaration
namespace geometry {
template <typename FloatType, typename IndexType>
class Cell2D;
template <typename FloatType, typename IndexType>
class Cell3D;
}  // namespace geometry

// forward declaration
namespace qfree {
template <bool PPoly, typename FloatType, typename IndexType>
using AreaIntegral2D =
    datastructure::TriMatrix<PPoly, false, FloatType, IndexType>;
template <bool PPoly, typename FloatType, typename IndexType>
using EdgeIntegral2D =
    datastructure::TriMatrix<PPoly, true, FloatType, IndexType>;
template <bool PPoly, typename FloatType, typename IndexType>
std::pair<
    AreaIntegral2D<PPoly, FloatType, IndexType>,
    EdgeIntegral2D<PPoly, FloatType, IndexType>>
integrateMonomialsQFree2D(
    const geometry::Cell2D<FloatType, IndexType>& cell, IndexType deg);
template <bool PPoly, typename FloatType, typename IndexType>
using VolumeIntegral3D =
    datastructure::TetraTensor<PPoly, false, FloatType, IndexType>;
template <bool PPoly, typename FloatType, typename IndexType>
using LowerIntegral3D =
    datastructure::TetraTensor<PPoly, true, FloatType, IndexType>;
template <bool PPoly, bool Pruning, typename FloatType, typename IndexType>
std::pair<
    VolumeIntegral3D<PPoly, FloatType, IndexType>,
    LowerIntegral3D<PPoly, FloatType, IndexType>>
integrateMonomialsQFree3D(
    const geometry::Cell3D<FloatType, IndexType>& elem, IndexType deg);
}  // namespace qfree

namespace geometry {

enum CellInitOptions : uint32_t {
  CellInitVtxOnly = 0ULL,
  CellInitNormals = (1ULL << 0ULL),
  CellInitLocalMaps = (1ULL << 1ULL),
  CellInitInverseMaps = (1ULL << 2ULL),
  CellInitEdgeToCompute = (1ULL << 3ULL),
  CellInitFaces = (1ULL << 4ULL),
  CellInitBBox = (1ULL << 5ULL),
  CellInitDiameter = (1ULL << 6ULL),
  CellInitMeasure = (1ULL << 7ULL),
  CellInitBarycenter = (1ULL << 8ULL),
  CellInitFaceDiameter = (1ULL << 9ULL),
  CellInitFaceKb = (1ULL << 10ULL),
  CellInitInscribedDiameter = (1ULL << 11ULL),
  CellInitAll = 0xFFFFFFFFUL,
};

using CellInitOptionsType = std::underlying_type_t<CellInitOptions>;

namespace internal {
CellInitOptionsType normalizeCellFlags(CellInitOptionsType cell_init_options) {
  if (cell_init_options & CellInitInscribedDiameter) {
    cell_init_options |= CellInitNormals;
    cell_init_options |= CellInitBarycenter;
  }
  return cell_init_options;
}
}  // namespace internal

template <typename FloatType, typename IndexType = int32_t>
class Cell2D {
 public:
  Cell2D() = default;
  Cell2D(
      const Mesh2D<FloatType, IndexType>& mesh,
      IndexType cell_id,
      CellInitOptionsType cell_init_options = CellInitVtxOnly);

  void computeBbox() {
    m_bbox.col(0) = m_vtxs.rowwise().minCoeff();
    m_bbox.col(1) = m_vtxs.rowwise().maxCoeff();
  }

  void computeNormals();
  void computeCellDiameter();
  void computeFaceDiameter();
  void computeInscribedDiameter();
  void computeFaceKb();

  void computeMeasure(bool compute_baricent);

  const auto& vtxs() const { return m_vtxs; }
  auto& vtxs() { return m_vtxs; }
  const auto& bbox() const { return m_bbox; }
  const auto& normals() const { return m_normals; }
  Eigen::Index nfaces() const { return m_vtxs.cols(); }
  Eigen::Index nedges() const { return m_vtxs.cols(); }
  const auto& barycenter() const { return m_barycenter; }
  auto diameter() const { return m_diameter; }
  auto inscribedDiameter() const { return m_inscribed_diameter; }
  auto measure() const { return m_measure; }
  auto frontierMeasure() const { return m_frontier_measure; }
  const auto& faceDiam() const { return m_face_diameter; }
  const auto& faceKb() const { return m_face_kb; }

 protected:
  void init(CellInitOptionsType cell_init_options);
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> m_vtxs;
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> m_normals;
  Eigen::Matrix<FloatType, 2, 2> m_bbox;
  FloatType m_diameter = 0.0;
  FloatType m_inscribed_diameter = 0.0;
  FloatType m_measure = 0.0;
  FloatType m_frontier_measure = 0.0;
  Eigen::Vector<FloatType, -1> m_face_measures;
  Eigen::Vector<FloatType, 2> m_barycenter;

  Eigen::Vector<FloatType, -1> m_face_diameter;
  Eigen::Vector<FloatType, -1> m_face_kb;
};

template <typename FloatType, typename IndexType>
class Cell3D {
 public:
  Cell3D() = default;

  Cell3D(
      const datastructure::CrsMapUncompressed<IndexType>& faces,
      const std::vector<Point<FloatType, 3>>& coords,
      CellInitOptionsType cell_init_options = CellInitAll);

  Cell3D(
      const Mesh3D<FloatType, IndexType>& mesh,
      IndexType cell_id,
      CellInitOptionsType cell_init_options = CellInitVtxOnly);

  void computeBbox() {
    m_bbox.col(0) = m_vtxs.rowwise().minCoeff();
    m_bbox.col(1) = m_vtxs.rowwise().maxCoeff();
  }

  void init(CellInitOptionsType cell_init_options);

  void computeCellDiameter();

  void computeMeasure(bool compute_barycenter);
  void computeNormals();

  void computeInscribedDiameter();
  void computeFaceDiameter();
  void computeFaceKb();

  const auto& vtxs() const { return m_vtxs; }
  auto& vtxs() { return m_vtxs; }
  const auto& faces() const { return m_faces; }
  Eigen::Index nfaces() const { return m_faces.size(); }
  Eigen::Index nedges() const {
    assert(m_local_map_built);
    return m_edges.size();
  }
  const auto& normals() const { return m_normals; }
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
  const auto& barycenter() const { return m_barycenter; }
  auto diameter() const { return m_diameter; }
  auto measure() const { return m_measure; }
  auto frontier_measure() const { return m_frontier_measure; }
  const auto& faceDiam() const { return m_face_diameter; }
  const auto& faceKb() const { return m_face_kb; }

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
  // list of indices of the edges that necessitates the integrals to be
  // computed
  std::vector<IndexType> m_edges_to_compute;

  datastructure::CrsMap<IndexType, IndexType> m_vtx_to_faces;
  datastructure::CrsMap<IndexType, IndexType> m_vtx_to_edge;
  datastructure::CrsMap<IndexType, IndexType> m_face_to_edge;

  FloatType m_diameter = 0.0;
  FloatType m_inscribed_diameter = 0.0;
  FloatType m_measure = 0.0;
  FloatType m_frontier_measure = 0.0;
  Eigen::Vector<FloatType, -1> m_face_measures;
  Eigen::Vector<FloatType, 3> m_barycenter;

  Eigen::Vector<FloatType, -1> m_face_diameter;
  Eigen::Vector<FloatType, -1> m_face_kb;
};

template <
    std::size_t Dim,
    typename FloatType,
    typename IndexType,
    typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using Cell = std::conditional_t<
    Dim == 2,
    Cell2D<FloatType, IndexType>,
    Cell3D<FloatType, IndexType>>;

extern template class Cell2D<double, int32_t>;
// extern template class Cell2D<double, uint32_t>;
// extern template class Cell2D<double, int64_t>;
// extern template class Cell2D<double, uint64_t>;
extern template class Cell3D<double, int32_t>;
// extern template class Cell3D<double, uint32_t>;
// extern template class Cell3D<double, int64_t>;
// extern template class Cell3D<double, uint64_t>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_CELL_HPP_
