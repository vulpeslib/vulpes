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

#ifndef VULPES_GEOMETRY_CELL_HPP_
#define VULPES_GEOMETRY_CELL_HPP_

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType>
struct Cell2D {
  Cell2D() = default;
  template <typename IndexType>
  Cell2D(const Mesh2D<FloatType, IndexType>& mesh, IndexType cell_id) {
    // TODO
  }
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> vtxs;
};

template <typename FloatType, typename IndexType>
struct Cell3D {
  Cell3D(const datastructure::CrsMapUncompressed<IndexType>& faces_,
         const std::vector<Point<FloatType, 3>>& coords_)
      : faces(faces_.template compress<IndexType>()), coords(coords_) {
    buildEdgeToFace();
    buildVtxMaps();
    findEdgesToCompute();
  }

  Cell3D(const Mesh3D<FloatType, IndexType>& mesh, IndexType cell_id) {
    std::unordered_map<IndexType, IndexType> global_to_local;
    for (const auto vtx_id : mesh.getCellToVtxMap()[cell_id]) {
      global_to_local[vtx_id] = coords.size();
      coords.push_back(mesh.getVertexes()[vtx_id]);
    }
    for (const auto edge_id : mesh.getCellToEdgeMap()[cell_id]) {
      edges.push_back(global_to_local[mesh.getEdgeToVertexMap()[edge_id]]);
    }
    datastructure::CrsMapUncompressed<IndexType> uncompressed_faces;
    for (const auto face_id : mesh.getCellToFacetMap()[cell_id]) {
      uncompressed_faces.push_back({});
      for (const auto vtx_id : mesh.getFacetToVtxMap()[face_id]) {
        uncompressed_faces[uncompressed_faces.size() - 1].push_back(
            global_to_local[vtx_id]);
      }
    }
    faces = uncompressed_faces.template compress<IndexType>();
    buildVtxMaps();
    findEdgesToCompute();
  }

  void buildEdgeToFace();
  void buildVtxMaps();
  void findEdgesToCompute();
  void findEdgesToCompute_v2();

  // list of indices defining a face (order must point towards outer normal)
  datastructure::CrsMap<IndexType, IndexType> faces;
  // pairs of indices defining and edge
  std::vector<std::array<IndexType, 2>> edges;
  // list of physical coordinates
  std::vector<Point<FloatType, 3>> coords;
  // map each edge to the two faces (indexes) to which the edge belongs to
  // the order is important, because the two edges are traversed in opposed
  // ways in order to point towards the outer normal, the first face is the
  // one where the edges are traversed in increasing order of the indices
  std::vector<std::array<IndexType, 2>> edges_to_faces;
  // origin of the coordinates system for each face as the index of a vertex
  std::vector<IndexType> face_xF_idx;
  // list of indices of the edges that necessitates the integrals to be computed
  std::vector<IndexType> edges_to_compute;

  datastructure::CrsMap<IndexType, IndexType> vtx_to_faces;
  datastructure::CrsMap<IndexType, IndexType> vtx_to_edge;
};

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::buildVtxMaps() {
  datastructure::CrsMapUncompressed<IndexType> uncompressed_vtx_to_faces;
  for(IndexType face_id = 0; face_id < faces.size(); ++face_id) {
    for(IndexType vtx_id : faces[face_id]) {
      uncompressed_vtx_to_faces[vtx_id].push_back(face_id);
    }
  }
  vtx_to_faces = uncompressed_vtx_to_faces.template compress<IndexType>();
  //
  datastructure::CrsMapUncompressed<IndexType> uncompressed_vtx_to_edge;
  for(IndexType edge_id = 0; edge_id < edges.size(); ++edge_id) {
    for(IndexType vtx_id : edges[edge_id]) {
      uncompressed_vtx_to_edge[vtx_id].push_back(edge_id);
    }
  }
  vtx_to_edge = uncompressed_vtx_to_edge.template compress<IndexType>();
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::buildEdgeToFace() {
  // edges_to_faces
  std::vector<std::tuple<std::array<IndexType, 2>, IndexType, bool>>
      face_edge_flat_map;
  for (size_t fi = 0; fi < faces.size(); ++fi) {
    for (size_t i = 0; i < faces[fi].size(); ++i) {
      size_t i1 = (i + 1) % faces[fi].size();
      bool ordered = false;
      if (faces[fi][i] < faces[fi][i1]) {
        edges.push_back({faces[fi][i], faces[fi][i1]});
        ordered = true;
      } else {
        edges.push_back({faces[fi][i1], faces[fi][i]});
        ordered = false;
      }
      face_edge_flat_map.push_back({edges.back(), fi, ordered});
    }
  }

  std::set<std::array<IndexType, 2>> edges_unq(edges.begin(), edges.end());
  edges.assign(edges_unq.begin(), edges_unq.end());

  edges_to_faces.resize(edges.size(),
                        std::array<IndexType, 2>{IndexType(-1), IndexType(-1)});
  for (size_t i = 0; i < face_edge_flat_map.size(); ++i) {
    size_t edge_idx = 0;
    while (edges[edge_idx] != std::get<0>(face_edge_flat_map[i])) {
      edge_idx++;
    }
    const bool ordered = std::get<2>(face_edge_flat_map[i]);
    edges_to_faces[edge_idx][1 - static_cast<int>(ordered)] =
        std::get<1>(face_edge_flat_map[i]);
  }
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::findEdgesToCompute() {
  // edges_to_compute
  // TODO: the heuristic is ok, but maybe can be implemented more efficiently
  // if we loop over the edges and exploit the face2edge and edge2face maps
  std::vector<bool> face_mask(faces.size(), true);
  IndexType remaining_faces = faces.size();
  face_xF_idx.resize(faces.size(), -1);
  std::vector<unsigned char> table(coords.size());
  while (remaining_faces) {
    std::fill(table.begin(), table.end(), 0);
    for (size_t fi = 0; fi < faces.size(); ++fi) {
      const unsigned char have_face = static_cast<unsigned char>(face_mask[fi]);
      for (IndexType vtx : faces[fi]) {
        table[vtx] += have_face;
      }
    }

    const size_t idx = std::distance(
        table.begin(), std::max_element(table.begin(), table.end()));
    assert(idx < table.size());
    for (size_t fi = 0; fi < faces.size(); ++fi) {
      if (std::find(faces[fi].begin(), faces[fi].end(), idx) !=
          faces[fi].end()) {
        face_xF_idx[fi] = idx;
        remaining_faces -= face_mask[fi];
        face_mask[fi] = false;
      }
    }
  }

  for (size_t fi = 0; fi < faces.size(); ++fi) {
    for (size_t i = 0; i < faces[fi].size(); ++i) {
      size_t i1 = (i + 1) % faces[fi].size();
      if (faces[fi][i] != face_xF_idx[fi] && faces[fi][i1] != face_xF_idx[fi]) {
        const std::array<IndexType, 2> edge =
            (faces[fi][i] < faces[fi][i1])
                ? std::array<IndexType, 2>{faces[fi][i], faces[fi][i1]}
                : std::array<IndexType, 2>{faces[fi][i1], faces[fi][i]};
        const auto edge_idx =
            std::distance(edges.cbegin(),
                          std::lower_bound(edges.cbegin(), edges.cend(), edge));

        if (std::find(edges_to_compute.cbegin(), edges_to_compute.cend(),
                      edge_idx) == edges_to_compute.cend()) {
          edges_to_compute.push_back(edge_idx);
        }
      }
    }
  }
}

template <typename FloatType, typename IndexType>
void Cell3D<FloatType, IndexType>::findEdgesToCompute_v2() {
  // edges_to_compute
  // TODO: the heuristic is ok, but maybe can be implemented more efficiently
  // if we loop over the edges and exploit the face2edge and edge2face maps
  std::vector<bool> face_mask(faces.size(), true);
  IndexType remaining_faces = faces.size();
  face_xF_idx.resize(faces.size(), -1);
  // count how many faces are attached to each vertex
  std::vector<int32_t> vtx_faces_count(coords.size());
  // at each iteration we pick a new center xF for some faces as the vertex of
  // the polyhedron that has more faces (still) attached to it
  while (remaining_faces) {
    std::fill(vtx_faces_count.begin(), vtx_faces_count.end(), 0);
    for (IndexType fi = 0; fi < faces.size(); ++fi) {
      const int32_t have_face = static_cast<int32_t>(face_mask[fi]);
      for (IndexType vtx : faces[fi]) {
        // if we still need to compute the face
        vtx_faces_count[vtx] += have_face;
      }
    }

    // find the vertex with most faces
    const size_t idx = std::distance(
        vtx_faces_count.begin(),
        std::max_element(vtx_faces_count.begin(), vtx_faces_count.end()));
    assert(idx < vtx_faces_count.size());

    // remove from the edges_to_compute the edges that have this vertex as an
    // end
    for (IndexType fi : vtx_to_faces[idx]) {
      face_xF_idx[fi] = idx;
      remaining_faces -= face_mask[fi];
      face_mask[fi] = false;

      for (IndexType edge_id : vtx_to_edge[idx]) {
        edges_to_compute[edge_id] = -1;
      }
    }
  }

  // remove -1 from edges_to_compute
  std::size_t new_size = 0;
  for (std::size_t i = 0; i < edges_to_compute.size(); ++i) {
    if (edges_to_compute[i] != -1) {
      edges_to_compute[new_size++] = edges_to_compute[i];
    }
  }
  edges_to_compute.resize(new_size);
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_CELL_HPP_
