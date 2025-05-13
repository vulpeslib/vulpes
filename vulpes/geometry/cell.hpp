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
  void computeBbox();
  void computeNormals();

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
      bool find_edges_to_compute = true);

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

  void computeBbox();
  void init(
      bool compute_normals,
      bool build_local_maps,
      bool build_inverse_maps,
      bool find_edges_to_compute);
  void computeNormals();
  void buildEdgeToFace();
  void buildInverseMaps();
  void findEdgesToCompute();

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

template <
    std::size_t Dim,
    typename FloatType,
    typename IndexType,
    typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using Cell = std::
    conditional_t<Dim == 2, Cell2D<FloatType>, Cell3D<FloatType, IndexType>>;

extern template class Cell2D<double>;
extern template class Cell3D<double, int32_t>;
extern template class Cell3D<double, uint32_t>;
extern template class Cell3D<double, int64_t>;
extern template class Cell3D<double, uint64_t>;

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_CELL_HPP_
