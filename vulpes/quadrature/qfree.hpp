// ------------------------------------------------------------------------------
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
// ------------------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_QUADRATURE_QFREE_HPP_
#define VULPES_QUADRATURE_QFREE_HPP_

#include <Eigen/Core>
#include <Eigen/Dense>
#include <cassert>
#include <unordered_set>
#include <unsupported/Eigen/CXX11/Tensor>
#include <variant>
#include <vector>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qfree {

///////////////////////////////////////////////////////////////////////////////
// 2D
///////////////////////////////////////////////////////////////////////////////

template <typename FloatType, typename IndexType>
struct Cell2D {
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> vtxs;
};

namespace tensor {

template <bool Triangular, bool Tensor, typename DataType, typename IndexType>
class TriMatrix {
 public:
  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  TriMatrix(IndexType tri_dim)
      : m_tri_dim(tri_dim),
        m_tensor_size(1ULL),
        m_tri_size(Triangular ? (tri_dim + 1) * tri_dim / 2
                              : tri_dim * tri_dim),
        m_data(m_tri_size * m_tensor_size) {}

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  TriMatrix(IndexType tri_dim, IndexType tensor_size)
      : m_tri_dim(tri_dim),
        m_tensor_size(tensor_size),
        m_tri_size(Triangular ? (tri_dim + 1) * tri_dim / 2
                              : tri_dim * tri_dim),
        m_data(m_tri_size * tensor_size) {}

  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j) const {
    return m_data[ij(i, j)];
  }

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j, IndexType k) const {
    return m_data[ijk(i, j, k)];
  }

  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  DataType& operator()(IndexType i, IndexType j) {
    return m_data[ij(i, j)];
  }

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  DataType& operator()(IndexType i, IndexType j, IndexType k) {
    return m_data[ijk(i, j, k)];
  }

 private:
  const IndexType m_tri_dim;
  const IndexType m_tensor_size;
  const IndexType m_tri_size;
  std::vector<DataType> m_data;

  inline IndexType ij(IndexType i, IndexType j) const {
    if constexpr (Triangular) {
      return (i + j) * (i + j + 1) / 2 + j;
    } else {
      return i * m_tri_dim + j;
    }
  }

  inline IndexType ijk(IndexType i, IndexType j, IndexType k) const {
    return ij(i, j) + k * m_tri_size;
  }
};

template <bool Triangular, bool Tensor, typename DataType, typename IndexType>
class TetraTensor {
 public:
  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  TetraTensor(IndexType tri_dim)
      : tri_dim(tri_dim),
        tensor_size(1ULL),
        tri_size(Triangular ? (tri_dim + 2) * (tri_dim + 1) * tri_dim / 6
                            : tri_dim * tri_dim * tri_dim),
        data(tri_size * tensor_size) {}

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  TriMaTetraTensortrix(IndexType tri_dim, IndexType tensor_size)
      : tri_dim(tri_dim),
        tensor_size(tensor_size),
        tri_size(Triangular ? (tri_dim + 2) * (tri_dim + 1) * tri_dim / 6
                            : tri_dim * tri_dim * tri_dim),
        data(tri_size * tensor_size) {}

  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j, IndexType k) const {
    return data[ijk(i, j, k)];
  }

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j, IndexType k,
                             IndexType l) const {
    return data[ijkl(i, j, k, l)];
  }

  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  DataType& operator()(IndexType i, IndexType j, IndexType k) {
    return data[ijk(i, j, k)];
  }

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  DataType& operator()(IndexType i, IndexType j, IndexType k, IndexType l) {
    return data[ijkl(i, j, k, l)];
  }

 private:
  const IndexType tri_dim;
  const IndexType tensor_size;
  const IndexType tri_size;
  std::vector<DataType> data;

  inline IndexType ijk(IndexType i, IndexType j, IndexType k) const {
    if constexpr (Triangular) {
      return (i + j + k) * (i + j + k + 1) * (i + j + k + 2) / 6 +
             (i + j) * (i + j + 1) / 2 + k;
    } else {
      return (k * tri_dim + i) * tri_dim + j;
    }
  }

  inline IndexType ijkl(IndexType i, IndexType j, IndexType k,
                        IndexType l) const {
    return ijk(i, j, k) + l * tri_size;
  }
};

}  // namespace tensor

template <bool PPoly, typename FloatType, typename IndexType>
using AreaIntegral2D = tensor::TriMatrix<PPoly, false, FloatType, IndexType>;

template <bool PPoly, typename FloatType, typename IndexType>
using EdgeIntegral2D = tensor::TriMatrix<PPoly, true, FloatType, IndexType>;

template <bool PPoly, typename FloatType, typename IndexType>
std::pair<AreaIntegral2D<PPoly, FloatType, IndexType>,
          EdgeIntegral2D<PPoly, FloatType, IndexType>>
quadratureFree2D(const Cell2D<FloatType, IndexType>& cell, IndexType deg) {
  constexpr FloatType Dim = 2.0;
  using AreaIntegral = AreaIntegral2D<PPoly, FloatType, IndexType>;
  using EdgeIntegral = EdgeIntegral2D<PPoly, FloatType, IndexType>;

  const IndexType n_vtxs = cell.vtxs.cols();
  const IndexType deg1 = deg + 1;
  AreaIntegral area_ints(deg1);
  EdgeIntegral edge_ints(deg1, n_vtxs);

  // avoid reallocation of caching buffer for monomial powers
  // at each loop it is fully over-written
  std::vector<std::array<FloatType, 2>> vxy(deg1);
  for (IndexType vi = 0; vi < n_vtxs; ++vi) {
    const FloatType x1 = cell.vtxs(0, vi);
    const FloatType y1 = cell.vtxs(1, vi);
    const FloatType x2 = cell.vtxs(0, (vi + 1) % n_vtxs);
    const FloatType y2 = cell.vtxs(1, (vi + 1) % n_vtxs);

    // components of unnormalized normal to the edge
    const FloatType y2y1 = y2 - y1;
    const FloatType x1x2 = x1 - x2;
    // length of the edge
    const FloatType dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
    // bi = <a_i, x> = unit normal dot any point of the edge (
    // we pick the first extrema (x1, y1)
    const FloatType bi = (y2y1 * x1 + x1x2 * y1) / dij;

    edge_ints(0, 0, vi) = dij;
    area_ints(0, 0) += bi * dij / Dim;

    // handle the case where i or j is equal to zero (in x^i * y^j)
    // and cache the pair values (x^k, y^k) to be used later
    vxy[0] = {{x2, y2}};
    for (IndexType k = 1; k < deg1; ++k) {
      vxy[k] = {{vxy[k - 1][0] * x2, vxy[k - 1][1] * y2}};
      const FloatType den_edge = k + 1;
      edge_ints(k, 0, vi) =
          (dij * vxy[k - 1][0] + x1 * k * edge_ints(k - 1, 0, vi)) / den_edge;
      edge_ints(0, k, vi) =
          (dij * vxy[k - 1][1] + y1 * k * edge_ints(0, k - 1, vi)) / den_edge;
      const FloatType den = k + 2;
      area_ints(k, 0) += bi * edge_ints(k, 0, vi) / den;
      area_ints(0, k) += bi * edge_ints(0, k, vi) / den;
    }

    // full recursive formula for edge/area integral
    for (IndexType i = 1; i < deg1; ++i) {
      for (IndexType j = 1; j < deg1; ++j) {
        const IndexType i_j = i + j;
        // handle the monomial of the space P^k or Q^k
        if constexpr (PPoly) {
          if (i_j > deg) continue;
        }
        const auto edge_int_ij = (dij * vxy[i - 1][0] * vxy[j - 1][1] +
                                  x1 * i * edge_ints(i - 1, j, vi) +
                                  y1 * j * edge_ints(i, j - 1, vi)) /
                                 (1 + i_j);
        edge_ints(i, j, vi) = edge_int_ij;
        area_ints(i, j) += bi * edge_int_ij / (2 + i_j);
      }
    }
  }

  return {area_ints, edge_ints};
}

///////////////////////////////////////////////////////////////////////////////
// 3D
///////////////////////////////////////////////////////////////////////////////

template <typename T>
using Point = Eigen::Matrix<T, 3, 1>;

template <typename FloatType, typename IndexType>
struct Cell3D {
  Cell3D(const std::vector<std::vector<IndexType>>& faces_,
         const std::vector<std::array<FloatType, 3>>& coords_)
      : faces(faces_) {
    // to eigen
    for (const auto& coo : coords_) {
      Point<FloatType> pt;
      pt << coo[0], coo[1], coo[2];
      coords.push_back(pt);
    }

    // edges_to_faces
    std::vector<std::tuple<std::array<IndexType, 2>, IndexType, bool>>
        face_edge_flat_map;
    for (size_t fi = 0; fi < faces.size(); ++fi) {
      const auto& face = faces[fi];
      for (size_t i = 0; i < face.size(); ++i) {
        size_t i1 = (i + 1) % face.size();
        bool ordered;
        if (face[i] < face[i1]) {
          edges.push_back({face[i], face[i1]});
          ordered = true;
        } else {
          edges.push_back({face[i1], face[i]});
          ordered = false;
        }
        face_edge_flat_map.push_back({edges.back(), fi, ordered});
      }
    }

    std::set edges_unq(edges.begin(), edges.end());
    edges.assign(edges_unq.begin(), edges_unq.end());

    edges_to_faces.resize(edges.size(), std::array<IndexType, 2>{-1U, -1U});
    for (size_t i = 0; i < face_edge_flat_map.size(); ++i) {
      size_t edge_idx = 0;
      while (edges[edge_idx] != std::get<0>(face_edge_flat_map[i])) {
        edge_idx++;
      }
      const bool ordered = std::get<2>(face_edge_flat_map[i]);
      edges_to_faces[edge_idx][1 - ordered] =
          std::get<1>(face_edge_flat_map[i]);
    }

    // edges_to_compute
    std::vector<bool> face_mask(faces.size(), true);
    IndexType remaining_faces = faces.size();
    face_xF_idx.resize(faces.size(), -1);
    std::vector<unsigned char> table(coords.size());
    while (remaining_faces) {
      std::fill(table.begin(), table.end(), 0);
      for (size_t fi = 0; fi < faces.size(); ++fi) {
        const unsigned char have_face = face_mask[fi];
        for (IndexType vtx : faces[fi]) {
          table[vtx] += have_face;
        }
      }

      const size_t idx = std::distance(
          table.cbegin(), std::max_element(table.cbegin(), table.cend()));
      assert(idx < table.size());
      for (size_t fi = 0; fi < faces.size(); ++fi) {
        if (std::find(faces[fi].cbegin(), faces[fi].cend(), idx) !=
            faces[fi].end()) {
          face_xF_idx[fi] = idx;
          remaining_faces -= face_mask[fi];
          face_mask[fi] = false;
        }
      }
    }

    for (IndexType fxfi : face_xF_idx) std::cout << fxfi << " ";
    std::cout << std::endl;

    for (size_t fi = 0; fi < faces.size(); ++fi) {
      const auto& face = faces[fi];
      for (size_t i = 0; i < face.size(); ++i) {
        size_t i1 = (i + 1) % face.size();
        if (face[i] != face_xF_idx[fi] && face[i1] != face_xF_idx[fi]) {
          const std::array<IndexType, 2> edge =
              (face[i] < face[i1])
                  ? std::array<IndexType, 2>{face[i], face[i1]}
                  : std::array<IndexType, 2>{face[i1], face[i]};
          const auto edge_idx = std::distance(
              edges.cbegin(),
              std::lower_bound(edges.cbegin(), edges.cend(), edge));

          if (std::find(edges_to_compute.cbegin(), edges_to_compute.cend(),
                        edge_idx) == edges_to_compute.cend())
            edges_to_compute.push_back(edge_idx);
        }
      }
    }

    std::cout << "Edge pruning reduction: "
              << 100.0 * (1. - edges_to_compute.size() / double(edges.size()))
              << "%" << std::endl;
    for (IndexType etc : edges_to_compute) std::cout << etc << " ";
    std::cout << std::endl;
  }

  // TODO: use flat vector
  // list of indices defining a face (order must point towards outer normal)
  std::vector<std::vector<IndexType>> faces;
  // pairs of indices defining and edge
  std::vector<std::array<IndexType, 2>> edges;
  // list of physical coordinates
  std::vector<Point<FloatType>> coords;
  // map each edge to the two faces (indexes) to which the edge belongs to
  // the order is important, because the two edges are traversed in opposed
  // ways in order to point towards the outer normal, the first face is the
  // one where the edges are traversed in increasing order of the indices
  std::vector<std::array<IndexType, 2>> edges_to_faces;
  // origin of the coordinates system for each face as the index of a vertex
  std::vector<IndexType> face_xF_idx;
  // list of indices of the edges that necessitates the integrals to be computed
  std::vector<IndexType> edges_to_compute;
};

template <typename FloatType>
using VolumeIntegral3D = Eigen::Tensor<FloatType, 3>;
template <typename FloatType>
using LowerIntegral3D = Eigen::Tensor<FloatType, 4>;

// TODO:
// - PPoly vs QPoly
// - linear faces
// - benchmarking (for loops order, ffast-math)
// - TetraTensor

/**
 * @brief Computes the volume and lower-dimensional integrals over a 3D element
 * without quadrature.
 *
 * This function calculates volume integrals (`VolumeIntegral3D`) and
 * lower-dimensional integrals (`LowerIntegral3D`) for the given 3D element
 * using an analytical, quadrature-free approach. The calculations involve
 * evaluating integrals over edges and faces of the element using monomial
 * expansions up to a specified degree. The template allows handling different
 * configurations for polynomials of space \mathbb{P}^k or \mathbb{Q}^k
 * (`PPoly`)
 *
 * @tparam PPoly A boolean template parameter to indicate if the function is
 * using monomials of the space \mathbb{P}^k. If true, the function skips
 * monomials where the sum of exponents is exceeding the degree.
 *
 * @tparam Pruning A boolean template parameter to indicate if the edge
 * pruning is applied. In order to apply it, it is necessary to assess
 * the topology of the cell and do suitable pre-computations.
 * TODO: which precompuations?
 *
 * @tparam FloatType The floating-point type used for computations (e.g.,
 * `float`, `double`).
 * @tparam IndexType The type used for indexing (typically an integer type).
 *
 * @param elem A constant reference to the `Cell3D<FloatType, IndexType>`
 * object, which defines the 3D element, including its vertices (`coords`),
 * edges (`edges`), faces (`faces`), and other structural details.
 * @param deg The degree of the polynomial or monomial expansions used for
 * computing the integrals.
 *
 * @return A pair of integrals:
 *   - `VolumeIntegral3D<FloatType>`: The integral over the volume of the
 * element.
 *   - `LowerIntegral3D<FloatType>`: The integrals over the faces
 * components.
 *
 * @note
 * The algorithm is composed by two steps:
 * 1. Caching of needed quantities (e.g. edge - vertex distances)
 * 2. Integrals computations
 *
 * The integrals are computed in a non-recursive manner, starting for the
 * vertexes, then edges, faces and finally volume. The center x_0 of the
 * entities defining the polyhedron is choosen to be a vertex of the
 * entity itself for edges and faces, and the origin (0, 0, 0) for the volume.
 * The reason is that this allows for pruning of edge integrals in the
 * computation of face integrals. Since the faces integrals are often needed,
 * instead of pruning the face integrals during the computation of the volume
 * integral, it is more convenient to avoid the sum of lower order monomials
 * for the volume. Indeed this approach is a merge of Chin & Sukumar work
 * (which is non-recursive) and the pruning technique proposed by Radley,
 * Houston & Hubbard.
 *
 * Several other modifications are applied in order to enhance efficiency.
 * For more details see the comments in the source code.
 *
 * References:
 * - Chin, Eric B., Jean B. Lasserre, and N. Sukumar. "Numerical integration of
 * homogeneous functions on convex and nonconvex polygons and polyhedra."
 * Computational Mechanics 56 (2015): 967-981.
 * - Antonietti, Paola F., Paul Houston, and Giorgio Pennesi. "Fast numerical
 * integration on polytopic meshes with applications to discontinuous Galerkin
 * finite element methods." Journal of Scientific Computing 77.3 (2018):
 * 1339-1370.
 * - Chin, Eric B., and N. Sukumar. "An efficient method to integrate
 * polynomials over polytopes and curved solids." Computer Aided Geometric
 * Design 82 (2020): 101914.
 * - Radley, Thomas J., Paul Houston, and Matthew E. Hubbard. "Quadrature-free
 * polytopic discontinuous Galerkin methods for transport problems." arXiv
 * preprint arXiv:2310.10406 (2023).
 */
template <bool PPoly, bool Pruning, typename FloatType, typename IndexType>
std::pair<VolumeIntegral3D<FloatType>, LowerIntegral3D<FloatType>>
quadratureFree3D__(const Cell3D<FloatType, IndexType>& elem, IndexType deg) {
  const IndexType n_edges = elem.edges.size();
  const IndexType n_faces = elem.faces.size();
  const IndexType n_vtxs = elem.coords.size();
  const IndexType degd = deg + 1;
  // TODO: use a more suitable data structure if PPoly is true (and bench it)
  LowerIntegral3D<FloatType> I_edges(degd, degd, degd, n_edges);
  LowerIntegral3D<FloatType> I_faces(degd, degd, degd, n_faces);
  VolumeIntegral3D<FloatType> I_vol(degd, degd, degd);

  I_edges.setZero();
  I_faces.setZero();
  I_vol.setZero();

  std::vector<FloatType> ds_face(n_faces);
  std::vector<Point<FloatType>> norm_faces(n_faces);
  for (IndexType fi = 0; fi < n_faces; ++fi) {
    // TODO: cache normal, using SVD on all vertexes of the face we
    // get more stable results
    const auto& face = elem.faces[fi];
    const auto& p1 = elem.coords[face[0]];
    const auto& p2 = elem.coords[face[1]];
    const auto& p3 = elem.coords[face[2]];

    const Point<FloatType> v1 = p2 - p1;
    const Point<FloatType> v2 = p3 - p1;

    Point<FloatType> normal_vector = v1.cross(v2);
    normal_vector /= normal_vector.norm();
    ds_face[fi] = normal_vector.dot(p1);
    norm_faces[fi] = normal_vector;
  }

  // length of the edge (distance between two points)
  std::vector<FloatType> dij(n_edges);
  // signed distance between the current edge and the origin for
  // the first/second face to which this edge belongs to
  std::vector<FloatType> bi1(n_edges);
  std::vector<FloatType> bi2(n_edges);
  for (IndexType ei = 0; ei < n_edges; ++ei) {
    const IndexType e1 = elem.edges[ei][0];
    const IndexType e2 = elem.edges[ei][1];
    const Point<FloatType> x12 = elem.coords[e1] - elem.coords[e2];
    dij[ei] = x12.norm();

    const IndexType f1 = elem.edges_to_faces[ei][0];
    const IndexType f2 = elem.edges_to_faces[ei][1];

    // faces orings
    const auto& xF1 =
        elem.coords[Pruning ? elem.face_xF_idx[f1] : elem.faces[f1][0]];
    const auto& xF2 =
        elem.coords[Pruning ? elem.face_xF_idx[f2] : elem.faces[f2][0]];

    // normal to the current edge w.r.t. face 1 or 2
    const Point<FloatType> normal_edge_1 = norm_faces[f1].cross(x12);
    const Point<FloatType> normal_edge_2 = x12.cross(norm_faces[f2]);
    // signed distance
    bi1[ei] = normal_edge_1.dot(elem.coords[e1] - xF1) / normal_edge_1.norm();
    bi2[ei] = normal_edge_2.dot(elem.coords[e1] - xF2) / normal_edge_2.norm();
  }

  // now we compute the integrals
  // it follows an (ugly) manual corner case handling for
  // (i == 0) || (j == 0) || (k == 0)
  // into three loops.
  // In this way we avoid putting an `if` clause in the tripled nested
  // loop, which is very costly (we reduce the computational cost of ~20%)

  // 0. Case i == 0 && j == 0 && k == 0
  // TODO

  // 1. A single for loop for handling the case where two of the three
  // indices is zero.
  for (IndexType l = 1; l < degd; ++l) {
    const FloatType ijk1 = l + 1;
    const FloatType ijk2 = l + 2;
    const FloatType ijk3 = l + 3;
    const IndexType eii_max =
        Pruning ? elem.edges_to_compute.size() : elem.edges.size();
    for (IndexType eii = 0; eii < eii_max; ++eii) {
      const IndexType ei = Pruning ? elem.edges_to_compute[eii] : eii;
      const auto& xF_edge = elem.coords[elem.edges[ei][0]];
      const Eigen::Array<FloatType, 3, 1> x_other =
          elem.coords[elem.edges[ei][1]];
      const Eigen::Array<FloatType, 3, 1> one = Point<FloatType>::Ones();
      const Point<FloatType> x_other_l = vmath::upow(x_other, l, one);

      const FloatType Ix_edge =
          (dij[ei] * x_other_l[0] + l * xF_edge[0] * I_edges(l - 1, 0, 0, ei)) /
          ijk1;
      const FloatType Iy_edge =
          (dij[ei] * x_other_l[1] + l * xF_edge[1] * I_edges(0, l - 1, 0, ei)) /
          ijk1;
      const FloatType Iz_edge =
          (dij[ei] * x_other_l[2] + l * xF_edge[2] * I_edges(0, 0, l - 1, ei)) /
          ijk1;
      I_edges(l, 0, 0, ei) += Ix_edge;
      I_edges(0, l, 0, ei) += Iy_edge;
      I_edges(0, 0, l, ei) += Iz_edge;

      //
      const IndexType f1 = elem.edges_to_faces[ei][0];
      const IndexType f2 = elem.edges_to_faces[ei][1];
      I_faces(l, 0, 0, f1) += Ix_edge * bi1[ei] / ijk2;
      I_faces(l, 0, 0, f2) += Ix_edge * bi2[ei] / ijk2;
      I_faces(0, l, 0, f1) += Iy_edge * bi1[ei] / ijk2;
      I_faces(0, l, 0, f2) += Iy_edge * bi2[ei] / ijk2;
      I_faces(0, 0, l, f1) += Iz_edge * bi1[ei] / ijk2;
      I_faces(0, 0, l, f2) += Iz_edge * bi2[ei] / ijk2;
    }
    for (IndexType fi = 0; fi < n_faces; ++fi) {
      const auto& xF_face =
          elem.coords[Pruning ? elem.face_xF_idx[fi] : elem.faces[fi][0]];
      const FloatType Ix_face =
          l * xF_face[0] * I_faces(l - 1, 0, 0, fi) / ijk2;
      const FloatType Iy_face =
          l * xF_face[1] * I_faces(0, l - 1, 0, fi) / ijk2;
      const FloatType Iz_face =
          l * xF_face[2] * I_faces(0, 0, l - 1, fi) / ijk2;
      I_faces(l, 0, 0, fi) += Ix_face;
      I_faces(0, l, 0, fi) += Iy_face;
      I_faces(0, 0, l, fi) += Iz_face;
      I_vol(l, 0, 0) += ds_face[fi] * Ix_face / ijk3;
      I_vol(0, l, 0) += ds_face[fi] * Iy_face / ijk3;
      I_vol(0, 0, l) += ds_face[fi] * Iz_face / ijk3;
    }
  }

  // 2. A double for loop for handling the case where one of the three
  // indices is zero.
  std::vector<FloatType> monomial_eval_ij0(elem.coords.size());
  std::vector<FloatType> monomial_eval_i0k(elem.coords.size());
  std::vector<FloatType> monomial_eval_0jk(elem.coords.size());
  for (IndexType l1 = 1; l1 < degd; ++l1) {
    for (IndexType l2 = 1; l2 < degd; ++l2) {
      const IndexType ijk = l1 + l2;
      if constexpr (PPoly) {
        if (ijk > degd) continue;
      }
      const FloatType ijk1 = ijk + 1;
      const FloatType ijk2 = ijk + 2;
      const FloatType ijk3 = ijk + 3;

      for (IndexType vi = 0; vi < n_vtxs; ++vi) {
        monomial_eval_ij0[vi] = vmath::upow(elem.coords[vi][0], l1) *
                                vmath::upow(elem.coords[vi][1], l2);
        monomial_eval_i0k[vi] = vmath::upow(elem.coords[vi][0], l1) *
                                vmath::upow(elem.coords[vi][2], l2);
        monomial_eval_0jk[vi] = vmath::upow(elem.coords[vi][1], l1) *
                                vmath::upow(elem.coords[vi][2], l2);
      }

      const IndexType eii_max =
          Pruning ? elem.edges_to_compute.size() : elem.edges.size();
      for (IndexType eii = 0; eii < eii_max; ++eii) {
        const IndexType ei = Pruning ? elem.edges_to_compute[eii] : eii;
        const auto& xF_edge = elem.coords[elem.edges[ei][0]];
        const IndexType x_other_idx = elem.edges[ei][1];

        const FloatType Ixy_edge =
            (dij[ei] * monomial_eval_ij0[x_other_idx] +
             l1 * xF_edge[0] * I_edges(l1 - 1, l2, 0, ei) +
             l2 * xF_edge[1] * I_edges(l1, l2 - 1, 0, ei)) /
            ijk1;
        const FloatType Ixz_edge =
            (dij[ei] * monomial_eval_i0k[x_other_idx] +
             l1 * xF_edge[0] * I_edges(l1 - 1, 0, l2, ei) +
             l2 * xF_edge[2] * I_edges(l1, 0, l2 - 1, ei)) /
            ijk1;
        const FloatType Iyz_edge =
            (dij[ei] * monomial_eval_0jk[x_other_idx] +
             l1 * xF_edge[1] * I_edges(0, l1 - 1, l2, ei) +
             l2 * xF_edge[2] * I_edges(0, l1, l2 - 1, ei)) /
            ijk1;
        I_edges(l1, l2, 0, ei) += Ixy_edge;
        I_edges(l1, 0, l2, ei) += Ixz_edge;
        I_edges(0, l1, l2, ei) += Iyz_edge;

        //
        const IndexType f1 = elem.edges_to_faces[ei][0];
        const IndexType f2 = elem.edges_to_faces[ei][1];
        I_faces(l1, l2, 0, f1) += Ixy_edge * bi1[ei] / ijk2;
        I_faces(l1, l2, 0, f2) += Ixy_edge * bi2[ei] / ijk2;
        I_faces(l1, 0, l2, f1) += Ixz_edge * bi1[ei] / ijk2;
        I_faces(l1, 0, l2, f2) += Ixz_edge * bi2[ei] / ijk2;
        I_faces(0, l1, l2, f1) += Iyz_edge * bi1[ei] / ijk2;
        I_faces(0, l1, l2, f2) += Iyz_edge * bi2[ei] / ijk2;
      }
      for (IndexType fi = 0; fi < n_faces; ++fi) {
        const auto& xF_face =
            elem.coords[Pruning ? elem.face_xF_idx[fi] : elem.faces[fi][0]];
        const FloatType Ixy_face =
            (l1 * xF_face[0] * I_faces(l1 - 1, l2, 0, fi) +
             l2 * xF_face[1] * I_faces(l1, l2 - 1, 0, fi)) /
            ijk2;
        const FloatType Ixz_face =
            (l1 * xF_face[0] * I_faces(l1 - 1, 0, l2, fi) +
             l2 * xF_face[2] * I_faces(l1, 0, l2 - 1, fi)) /
            ijk2;
        const FloatType Iyz_face =
            (l1 * xF_face[1] * I_faces(0, l1 - 1, l2, fi) +
             l2 * xF_face[2] * I_faces(0, l1, l2 - 1, fi)) /
            ijk2;
        I_faces(l1, l2, 0, fi) += Ixy_face;
        I_faces(l1, 0, l2, fi) += Ixz_face;
        I_faces(0, l1, l2, fi) += Iyz_face;
        I_vol(l1, l2, 0) += ds_face[fi] * Ixy_face / ijk3;
        I_vol(l1, 0, l2) += ds_face[fi] * Ixz_face / ijk3;
        I_vol(0, l1, l2) += ds_face[fi] * Iyz_face / ijk3;
      }
    }
  }

  // 3. A triple for loop for handling the case where all indices are different
  // from zero
  //
  // `monomial_eval` is completely over-written at each iteration, we allocate
  // it here to avoid reallocation (even if it breaks the minimum scope rule)
  std::vector<FloatType> monomial_eval(elem.coords.size());
  for (IndexType i = 1; i < degd; ++i) {
    for (IndexType j = 1; j < degd; ++j) {
      for (IndexType k = 1; k < degd; ++k) {
        const IndexType ijk = i + j + k;
        if constexpr (PPoly) {
          if (ijk > degd) continue;
        }
        const FloatType ijk2 = ijk + 2;

        for (IndexType vi = 0; vi < n_vtxs; ++vi) {
          monomial_eval[vi] = vmath::upow(elem.coords[vi][0], i) *
                              vmath::upow(elem.coords[vi][1], j) *
                              vmath::upow(elem.coords[vi][2], k);
        }

        const IndexType eii_max =
            Pruning ? elem.edges_to_compute.size() : elem.edges.size();
        for (IndexType eii = 0; eii < eii_max; ++eii) {
          const IndexType ei = Pruning ? elem.edges_to_compute[eii] : eii;
          const auto& xF_edge = elem.coords[elem.edges[ei][0]];
          FloatType I_edge_tmp = dij[ei] * monomial_eval[elem.edges[ei][1]];
          I_edge_tmp += i * xF_edge[0] * I_edges(i - 1, j, k, ei);
          I_edge_tmp += j * xF_edge[1] * I_edges(i, j - 1, k, ei);
          I_edge_tmp += k * xF_edge[2] * I_edges(i, j, k - 1, ei);
          I_edge_tmp /= (ijk + 1);
          I_edges(i, j, k, ei) = I_edge_tmp;

          //
          const IndexType f1 = elem.edges_to_faces[ei][0];
          I_faces(i, j, k, f1) += I_edge_tmp * bi1[ei] / ijk2;
          const IndexType f2 = elem.edges_to_faces[ei][1];
          I_faces(i, j, k, f2) += I_edge_tmp * bi2[ei] / ijk2;
        }
        for (IndexType fi = 0; fi < n_faces; ++fi) {
          const auto& xF_face =
              elem.coords[Pruning ? elem.face_xF_idx[fi] : elem.faces[fi][0]];
          FloatType I_face_tmp = 0.0;
          I_face_tmp += i * xF_face[0] * I_faces(i - 1, j, k, fi);
          I_face_tmp += j * xF_face[1] * I_faces(i, j - 1, k, fi);
          I_face_tmp += k * xF_face[2] * I_faces(i, j, k - 1, fi);
          I_face_tmp /= ijk2;
          I_faces(i, j, k, fi) += I_face_tmp;

          I_vol(i, j, k) += ds_face[fi] * I_faces(i, j, k, fi);
        }
        I_vol(i, j, k) /= (ijk + 3);
      }
    }
  }
  return {I_vol, I_faces};
}

template <bool PPoly, bool Pruning, typename FloatType, typename IndexType>
std::pair<VolumeIntegral3D<FloatType>, LowerIntegral3D<FloatType>>
quadratureFree3D(const Cell3D<FloatType, IndexType>& elem, IndexType deg) {
  const IndexType n_edges = elem.edges.size();
  const IndexType n_faces = elem.faces.size();
  const IndexType n_vtxs = elem.coords.size();
  const IndexType degd = deg + 1;
  // TODO: use a more suitable data structure if PPoly is true (and bench it)
  LowerIntegral3D<FloatType> I_edges(degd, degd, degd, n_edges);
  LowerIntegral3D<FloatType> I_faces(degd, degd, degd, n_faces);
  VolumeIntegral3D<FloatType> I_vol(degd, degd, degd);

  I_edges.setZero();
  I_faces.setZero();
  I_vol.setZero();

  std::vector<FloatType> ds_face(n_faces);
  std::vector<Point<FloatType>> norm_faces(n_faces);
  for (IndexType fi = 0; fi < n_faces; ++fi) {
    // TODO: cache normal, using SVD on all vertexes of the face we
    // get more stable results
    const auto& face = elem.faces[fi];
    const auto& p1 = elem.coords[face[0]];
    const auto& p2 = elem.coords[face[1]];
    const auto& p3 = elem.coords[face[2]];

    const Point<FloatType> v1 = p2 - p1;
    const Point<FloatType> v2 = p3 - p1;

    Point<FloatType> normal_vector = v1.cross(v2);
    normal_vector /= normal_vector.norm();

    ds_face[fi] = normal_vector.dot(p1);
    norm_faces[fi] = normal_vector;
  }

  // length of the edge (distance between two points)
  std::vector<FloatType> dij(n_edges);
  // signed distance between the current edge and the origin for
  // the first/second face to which this edge belongs to
  std::vector<FloatType> bi1(n_edges);
  std::vector<FloatType> bi2(n_edges);
  for (IndexType ei = 0; ei < n_edges; ++ei) {
    const IndexType e1 = elem.edges[ei][0];
    const IndexType e2 = elem.edges[ei][1];
    const Point<FloatType> x12 = elem.coords[e1] - elem.coords[e2];
    dij[ei] = x12.norm();

    const IndexType f1 = elem.edges_to_faces[ei][0];
    const IndexType f2 = elem.edges_to_faces[ei][1];

    // faces orings
    const auto& xF1 =
        elem.coords[Pruning ? elem.face_xF_idx[f1] : elem.faces[f1][0]];
    const auto& xF2 =
        elem.coords[Pruning ? elem.face_xF_idx[f2] : elem.faces[f2][0]];

    // normal to the current edge w.r.t. face 1 or 2
    const Point<FloatType> normal_edge_1 = norm_faces[f1].cross(x12);
    const Point<FloatType> normal_edge_2 = x12.cross(norm_faces[f2]);
    // signed distance
    bi1[ei] = normal_edge_1.dot(elem.coords[e1] - xF1) / normal_edge_1.norm();
    bi2[ei] = normal_edge_2.dot(elem.coords[e1] - xF2) / normal_edge_2.norm();
  }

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
          monomial_eval[vi] = vmath::upow(elem.coords[vi][0], i) *
                              vmath::upow(elem.coords[vi][1], j) *
                              vmath::upow(elem.coords[vi][2], k);
        }

        const IndexType eii_max =
            Pruning ? elem.edges_to_compute.size() : elem.edges.size();
        for (IndexType eii = 0; eii < eii_max; ++eii) {
          const IndexType ei = Pruning ? elem.edges_to_compute[eii] : eii;
          const auto& xF_edge = elem.coords[elem.edges[ei][0]];
          FloatType I_edge_tmp = dij[ei] * monomial_eval[elem.edges[ei][1]];
          if (i > 0) I_edge_tmp += i * xF_edge[0] * I_edges(i - 1, j, k, ei);
          if (j > 0) I_edge_tmp += j * xF_edge[1] * I_edges(i, j - 1, k, ei);
          if (k > 0) I_edge_tmp += k * xF_edge[2] * I_edges(i, j, k - 1, ei);
          I_edge_tmp /= (ijk + 1);
          I_edges(i, j, k, ei) = I_edge_tmp;

          //
          const IndexType f1 = elem.edges_to_faces[ei][0];
          I_faces(i, j, k, f1) += I_edge_tmp * bi1[ei] / ijk2;
          const IndexType f2 = elem.edges_to_faces[ei][1];
          I_faces(i, j, k, f2) += I_edge_tmp * bi2[ei] / ijk2;
        }
        for (IndexType fi = 0; fi < n_faces; ++fi) {
          const auto& xF_face =
              elem.coords[Pruning ? elem.face_xF_idx[fi] : elem.faces[fi][0]];
          FloatType I_face_tmp = 0.0;
          if (i > 0) I_face_tmp += i * xF_face[0] * I_faces(i - 1, j, k, fi);
          if (j > 0) I_face_tmp += j * xF_face[1] * I_faces(i, j - 1, k, fi);
          if (k > 0) I_face_tmp += k * xF_face[2] * I_faces(i, j, k - 1, fi);

          I_face_tmp /= ijk2;
          I_faces(i, j, k, fi) += I_face_tmp;
          I_vol(i, j, k) += ds_face[fi] * I_faces(i, j, k, fi);
        }
        I_vol(i, j, k) /= (ijk + 3);
      }
    }
  }
  return {I_vol, I_faces};
}

}  // namespace qfree
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QFREE_HPP_