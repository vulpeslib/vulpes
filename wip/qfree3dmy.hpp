#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <unordered_set>
#include <unsupported/Eigen/CXX11/Tensor>
#include <vector>

#include "profiler.h"
#include "sukumar_v1.hpp"

using FloatType = double;
using IndexType = uint32_t;

using AreaIntegral = Eigen::Tensor<FloatType, 3>;
using EdgeIntegral = Eigen::Tensor<FloatType, 4>;

template <typename T>
using Point = Eigen::Matrix<T, 3, 1>;

struct PolyhedronV2 {
  PolyhedronV2(const std::vector<std::vector<unsigned int>>& faces_,
               const std::vector<std::array<FloatType, 3>>& coords_)
      : faces(faces_) {
    // to eigen
    for (const auto& coo : coords_) {
      Point<FloatType> pt;
      pt << coo[0], coo[1], coo[2];
      coords.push_back(pt);
    }

    // edges_to_faces
    std::vector<std::pair<std::array<IndexType, 2>, IndexType>> flat_face_edge;
    for (size_t fi = 0; fi < faces.size(); ++fi) {
      const auto& face = faces[fi];
      face_has_zero.push_back(false);
      for (size_t i = 0; i < face.size(); ++i) {
        face_has_zero.back() = face_has_zero.back() || (face[i] == 0);
        size_t i1 = (i + 1) % face.size();
        if (face[i] < face[i1]) {
          edges.push_back({face[i], face[i1]});
        } else {
          edges.push_back({face[i1], face[i]});
        }
        flat_face_edge.push_back({edges.back(), fi});
      }
    }

    std::set edges_unq(edges.begin(), edges.end());
    edges.assign(edges_unq.begin(), edges_unq.end());

    edges_to_faces.resize(edges.size(), std::array<IndexType, 2>{-1U, -1U});
    for (size_t i = 0; i < flat_face_edge.size(); ++i) {
      size_t edge_idx = 0;
      while (edges[edge_idx] != flat_face_edge[i].first) {
        edge_idx++;
      }
      edges_to_faces[edge_idx][(edges_to_faces[edge_idx][0] != -1U)] =
          flat_face_edge[i].second;
    }

    // edges_to_compute
    std::vector<bool> face_mask(faces.size(), true);
    IndexType remaining_faces = faces.size();
    face_xF_idx.resize(faces.size(), -1);
    std::vector<unsigned char> table(coords.size());
    while (remaining_faces) {
      std::fill(table.begin(), table.end(), 0);
      for (size_t i = 0; i < faces.size(); ++i) {
        for (IndexType vtx : faces[i]) {
          table[vtx] += face_mask[i];
        }
      }
      const size_t idx = std::distance(
          table.cbegin(), std::max_element(table.cbegin(), table.cend()));
      for (size_t i = 0; i < faces.size(); ++i) {
        if (std::find(faces[i].cbegin(), faces[i].cend(), idx) !=
            faces[i].end()) {
          face_xF_idx[i] = idx;
          face_mask[i] = false;
          remaining_faces--;
        }
      }
    }

    for (IndexType fxfi : face_xF_idx) std::cout << fxfi << " ";
    std::cout << std::endl;

    std::unordered_set remove_vtx(face_xF_idx.begin(), face_xF_idx.end());
    for (size_t i = 0; i < edges.size(); ++i) {
      if ((remove_vtx.find(edges[i][0]) == remove_vtx.cend()) &&
          (remove_vtx.find(edges[i][1]) == remove_vtx.cend())) {
        edges_to_compute.push_back(i);
      }
    }

    for (IndexType etc : edges_to_compute) std::cout << etc << " ";
    std::cout << std::endl;
  }
  // TODO: use flat vector
  std::vector<std::vector<IndexType>> faces;
  std::vector<std::array<IndexType, 2>> edges;
  std::vector<Point<FloatType>> coords;
  std::vector<std::array<IndexType, 2>> edges_to_faces;
  std::vector<bool> face_has_zero;
  std::vector<IndexType> face_xF_idx;
  std::vector<IndexType> edges_to_compute;
};

inline FloatType distEdge(const Point<FloatType>& p1,
                          const Point<FloatType>& p12, FloatType d12,
                          const Point<FloatType>& p) {
  // https://math.stackexchange.com/questions/1905533/find-perpendicular-distance-from-point-to-line-in-3d
  const Point<FloatType> d = p12 / d12;
  const Point<FloatType> v = p - p1;
  const FloatType t = d.dot(v);
  const Point<FloatType> P = p1 + t * d;
  const Point<FloatType> Pp = P - p;
  return std::sqrt(Pp[0] * Pp[0] + Pp[1] * Pp[1] + Pp[2] * Pp[2]);
}

inline FloatType distFace(const Point<FloatType>& p1,
                          const Point<FloatType>& p2,
                          const Point<FloatType>& p3,
                          const Point<FloatType>& point) {
  // using the first three point to compute the normal to the plane
  // TODO: a more robust approach (SVD) or normal caching may be more suitable
  const Point<FloatType> v1 = p2 - p1;
  const Point<FloatType> v2 = p3 - p1;

  Point<FloatType> normal_vector = v1.cross(v2);
  normal_vector /= normal_vector.norm();

  return std::abs(normal_vector.dot(point - p1));
}

template <bool PPoly>
std::pair<AreaIntegral, EdgeIntegral> quadratureFree3D(const PolyhedronV2& elem,
                                                       IndexType deg) {
  const IndexType n_edges = elem.edges.size();
  const IndexType n_faces = elem.faces.size();
  const IndexType n_vtxs = elem.coords.size();
  const IndexType degd = deg + 1;
  // TODO: use a more suitable data structure if PPoly is true (and bench it)
  EdgeIntegral I_edges(degd, degd, degd, n_edges);
  EdgeIntegral I_faces(degd, degd, degd, n_faces);
  AreaIntegral I_vol(degd, degd, degd);

  I_edges.setZero();
  I_faces.setZero();
  I_vol.setZero();

  // TODO: try with loop unrolling
  const auto xF_vol = elem.coords[0];

  Profiler::start("my-edge-precomp");
  std::vector<FloatType> dij(n_edges);
  std::vector<FloatType> d1F(n_edges);
  std::vector<FloatType> d2F(n_edges);
  for (IndexType ei = 0; ei < n_edges; ++ei) {
    const IndexType e1 = elem.edges[ei][0];
    const IndexType e2 = elem.edges[ei][1];
    const Point<FloatType> e12 = elem.coords[e1] - elem.coords[e2];
    dij[ei] = std::sqrt(e12[0] * e12[0] + e12[1] * e12[1] + e12[2] * e12[2]);

    const IndexType f1 = elem.edges_to_faces[ei][0];
    const IndexType f2 = elem.edges_to_faces[ei][1];
    const auto& xF1 = elem.coords[elem.faces[f1][0]];
    const auto& xF2 = elem.coords[elem.faces[f2][0]];
    d1F[ei] = distEdge(elem.coords[e1], e12, dij[ei], xF1);
    d2F[ei] = distEdge(elem.coords[e1], e12, dij[ei], xF2);
  }
  Profiler::stop("my-edge-precomp");

  Profiler::start("my-face-precomp");
  std::vector<FloatType> ds_face(n_faces);
  for (IndexType fi = 0; fi < n_faces; ++fi) {
    // TODO: cache normal, using SVD on all vertexes of the face we 
    // get more stable results
    const auto& face = elem.faces[fi];
    const auto& p1 = elem.coords[face[0]];
    const auto& p2 = elem.coords[face[1]];
    const auto& p3 = elem.coords[face[2]];
    ds_face[fi] = distFace(p1, p2, p3, xF_vol);
  }
  Profiler::stop("my-face-precomp");

  Profiler::start("my-ijk-comp");
  // completely over-written at each iteration, here to avoid reallocation
  // even if it breaks the minimum scope rule
  std::vector<FloatType> monomial_eval(elem.coords.size());
  for (IndexType i = 0; i < degd; ++i) {
    for (IndexType j = 0; j < degd; ++j) {
      for (IndexType k = 0; k < degd; ++k) {
        const IndexType ijk = i + j + k;
        if constexpr (PPoly) {
          if (ijk > degd) continue;
        }
        const FloatType ijk2 = ijk + 2;

        for (IndexType vi = 0; vi < n_vtxs; ++vi) {
          monomial_eval[vi] = upow(elem.coords[vi][0], i) *
                              upow(elem.coords[vi][1], j) *
                              upow(elem.coords[vi][2], k);
        }

        for (IndexType ei : elem.edges_to_compute) {
          const auto& xF_edge = elem.coords[elem.edges[ei][0]];
          FloatType I_edge_tmp = dij[ei] * monomial_eval[elem.edges[ei][1]];
          if (i > 0) I_edge_tmp += i * xF_edge[0] * I_edges(i - 1, j, k, ei);
          if (j > 0) I_edge_tmp += j * xF_edge[1] * I_edges(i, j - 1, k, ei);
          if (k > 0) I_edge_tmp += k * xF_edge[2] * I_edges(i, j, k - 1, ei);
          I_edge_tmp /= (ijk + 1);
          I_edges(i, j, k, ei) = I_edge_tmp;

          //
          const IndexType f1 = elem.edges_to_faces[ei][0];
          I_faces(i, j, k, f1) += I_edge_tmp * d1F[ei] / ijk2;
          const IndexType f2 = elem.edges_to_faces[ei][1];
          I_faces(i, j, k, f2) += I_edge_tmp * d2F[ei] / ijk2;
        }
        for (IndexType fi = 0; fi < n_faces; ++fi) {
          const auto& xF_face = elem.coords[elem.face_xF_idx[fi]];
          FloatType I_face_tmp = 0.0;
          if (i > 0) I_face_tmp += i * xF_face[0] * I_faces(i - 1, j, k, fi);
          if (j > 0) I_face_tmp += j * xF_face[1] * I_faces(i, j - 1, k, fi);
          if (k > 0) I_face_tmp += k * xF_face[2] * I_faces(i, j, k - 1, fi);
          I_face_tmp /= ijk2;
          I_faces(i, j, k, fi) += I_face_tmp;

          if (!elem.face_has_zero[fi]) {
            I_vol(i, j, k) += ds_face[fi] * I_faces(i, j, k, fi);
          }
        }
        FloatType I_vol_tmp = 0.0;
        if (i > 0) I_vol_tmp += i * xF_vol[0] * I_vol(i - 1, j, k);
        if (j > 0) I_vol_tmp += j * xF_vol[1] * I_vol(i, j - 1, k);
        if (k > 0) I_vol_tmp += k * xF_vol[2] * I_vol(i, j, k - 1);
        I_vol(i, j, k) += I_vol_tmp;
        I_vol(i, j, k) /= (ijk + 3);
      }
    }
  }
  Profiler::stop("my-ijk-comp");

  return {I_vol, I_faces};
}