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

template <typename U, typename V,
          typename = std::enable_if_t<std::is_integral_v<V>>>
inline U ipow(U base, V exp, U result = U(1)) {
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return result;
}

using AreaIntegral = Eigen::Tensor<double, 3>;
using EdgeIntegral = Eigen::Tensor<double, 4>;

struct PolyhedronV2 {
  PolyhedronV2(const std::vector<std::vector<unsigned int>>& faces_,
               const std::vector<std::array<double, 3>>& coords_)
      : faces(faces_) {
    // to eigen
    for (const auto& coo : coords_) {
      Eigen::Vector3d pt;
      pt << coo[0], coo[1], coo[2];
      coords.push_back(pt);
    }

    // edges_to_faces
    std::vector<std::pair<std::array<uint32_t, 2>, uint32_t>> flat_face_edge;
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

    edges_to_faces.resize(edges.size(), std::array<uint32_t, 2>{-1U, -1U});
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
    uint32_t remaining_faces = faces.size();
    face_xF_idx.resize(faces.size(), -1);
    std::vector<unsigned char> table(coords.size());
    while (remaining_faces) {
      std::fill(table.begin(), table.end(), 0);
      for (size_t i = 0; i < faces.size(); ++i) {
        for (uint32_t vtx : faces[i]) {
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

    for (uint32_t fxfi : face_xF_idx) std::cout << fxfi << " ";
    std::cout << std::endl;

    std::unordered_set remove_vtx(face_xF_idx.begin(), face_xF_idx.end());
    for (size_t i = 0; i < edges.size(); ++i) {
      if ((remove_vtx.find(edges[i][0]) == remove_vtx.cend()) &&
          (remove_vtx.find(edges[i][1]) == remove_vtx.cend())) {
        edges_to_compute.push_back(i);
      }
    }

    for (uint32_t etc : edges_to_compute) std::cout << etc << " ";
    std::cout << std::endl;
  }
  // TODO: use flat vector
  std::vector<std::vector<uint32_t>> faces;
  std::vector<std::array<uint32_t, 2>> edges;
  std::vector<Eigen::Vector3d> coords;
  std::vector<std::array<uint32_t, 2>> edges_to_faces;
  std::vector<bool> face_has_zero;
  std::vector<uint32_t> face_xF_idx;
  std::vector<uint32_t> edges_to_compute;
};

inline double dist_edge(const Eigen::Vector3d& p1, const Eigen::Vector3d& p12,
                        double d12, const Eigen::Vector3d& p) {
  const Eigen::Vector3d d = p12 / d12;
  const Eigen::Vector3d v = p - p1;
  const double t = d.dot(v);
  const Eigen::Vector3d P = p1 + t * d;
  const Eigen::Vector3d Pp = P - p;
  return std::sqrt(Pp[0] * Pp[0] + Pp[1] * Pp[1] + Pp[2] * Pp[2]);
}

inline double dist_face(const Eigen::Vector3d& p1, const Eigen::Vector3d& p2,
                        const Eigen::Vector3d& p3,
                        const Eigen::Vector3d& point) {
  Eigen::Vector3d v1 = p2 - p1;
  Eigen::Vector3d v2 = p3 - p1;

  Eigen::Vector3d normal_vector = v1.cross(v2);
  normal_vector /= normal_vector.norm();

  return std::abs(normal_vector.dot(point - p1));
}

std::pair<AreaIntegral, EdgeIntegral> quadratureFree3D(const PolyhedronV2& elem,
                                                       int32_t deg) {
  const int32_t NE = elem.edges.size();
  const int32_t NF = elem.faces.size();
  const int32_t NV = elem.coords.size();
  const int32_t degd = deg + 1;
  EdgeIntegral I_edges(degd, degd, degd, NE);
  EdgeIntegral I_faces(degd, degd, degd, NF);
  AreaIntegral I_vol(degd, degd, degd);

  // TODO: try with loop unrolling
  const auto xF_vol = elem.coords[0];
  std::vector<double> dij;
  std::vector<double> d1F;
  std::vector<double> d2F;

  Profiler::start("my-edge-precomp");
  for (int32_t ei = 0; ei < NE; ++ei) {
    const auto e1 = elem.edges[ei][0];
    const auto e2 = elem.edges[ei][1];
    const Eigen::Vector3d e12 = elem.coords[e1] - elem.coords[e2];
    dij.push_back(
        std::sqrt(e12[0] * e12[0] + e12[1] * e12[1] + e12[2] * e12[2]));

    const auto f1 = elem.edges_to_faces[ei][0];
    const auto f2 = elem.edges_to_faces[ei][1];
    const auto& xF1 = elem.coords[elem.faces[f1][0]];
    const auto& xF2 = elem.coords[elem.faces[f2][0]];
    d1F.push_back(dist_edge(elem.coords[e1], e12, dij.back(), xF1));
    d2F.push_back(dist_edge(elem.coords[e1], e12, dij.back(), xF2));
  }
  Profiler::stop("my-edge-precomp");

  Profiler::start("my-face-precomp");
  std::vector<double> ds_face;
  for (int32_t fi = 0; fi < NF; ++fi) {
    // TODO: cache normal
    const auto& face = elem.faces[fi];
    const auto& p1 = elem.coords[face[0]];
    const auto& p2 = elem.coords[face[1]];
    const auto& p3 = elem.coords[face[2]];
    ds_face.push_back(dist_face(p1, p2, p3, xF_vol));
  }
  Profiler::stop("my-face-precomp");

  Profiler::start("my-ijk-comp");
  std::vector<double> monomial_eval(elem.coords.size());
  for (int32_t i = 0; i < degd; ++i) {
    for (int32_t j = 0; j < degd; ++j) {
      for (int32_t k = 0; k < degd; ++k) {
        const double ijk = i + j + k;
        const double ijk1 = ijk + 1.0;
        const double ijk2 = ijk + 2.0;
        const double ijk3 = ijk + 3.0;

        for (int32_t vi = 0; vi < NV; ++vi) {
          monomial_eval[vi] = ipow(elem.coords[vi][0], i) *
                              ipow(elem.coords[vi][1], j) *
                              ipow(elem.coords[vi][2], k);
        }

        for (int32_t ei : elem.edges_to_compute) {
          const auto& xF_edge = elem.coords[elem.edges[ei][0]];
          double I_edge_tmp = dij[ei] * monomial_eval[elem.edges[ei][1]];
          if (i > 0) I_edge_tmp += i * xF_edge[0] * I_edges(i - 1, j, k, ei);
          if (j > 0) I_edge_tmp += j * xF_edge[1] * I_edges(i, j - 1, k, ei);
          if (k > 0) I_edge_tmp += k * xF_edge[2] * I_edges(i, j, k - 1, ei);
          I_edge_tmp /= ijk1;
          I_edges(i, j, k, ei) = I_edge_tmp;

          //
          const auto f1 = elem.edges_to_faces[ei][0];
          I_faces(i, j, k, f1) += I_edge_tmp * d1F[ei] / (ijk2);
          const auto f2 = elem.edges_to_faces[ei][1];
          I_faces(i, j, k, f2) += I_edge_tmp * d2F[ei] / (ijk2);
        }
        for (int32_t fi = 0; fi < NF; ++fi) {
          const auto& xF_face = elem.coords[elem.face_xF_idx[fi]];
          double I_face_tmp = 0.0;
          if (i > 0) I_face_tmp += i * xF_face[0] * I_faces(i - 1, j, k, fi);
          if (j > 0) I_face_tmp += j * xF_face[1] * I_faces(i, j - 1, k, fi);
          if (k > 0) I_face_tmp += k * xF_face[2] * I_faces(i, j, k - 1, fi);
          I_face_tmp /= ijk2;
          I_faces(i, j, k, fi) += I_face_tmp;

          if (!elem.face_has_zero[fi]) {
            I_vol(i, j, k) += ds_face[fi] * I_faces(i, j, k, fi) / ijk3;
          }
        }
        double I_vol_tmp = 0.0;
        if (i > 0) I_vol_tmp += i * xF_vol[0] * I_vol(i - 1, j, k);
        if (j > 0) I_vol_tmp += j * xF_vol[1] * I_vol(i, j - 1, k);
        if (k > 0) I_vol_tmp += k * xF_vol[2] * I_vol(i, j, k - 1);
        I_vol(i, j, k) = I_vol_tmp / (ijk + 3.0);
      }
    }
  }
  Profiler::stop("my-ijk-comp");

  return {I_vol, I_faces};
}