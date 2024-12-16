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

#ifndef VULPES_QUADRATURE_QFREE_HPP_
#define VULPES_QUADRATURE_QFREE_HPP_

#include <Eigen/Core>
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qfree {

using geometry::Point;

///////////////////////////////////////////////////////////////////////////////
// 2D
///////////////////////////////////////////////////////////////////////////////

template <bool PPoly, typename FloatType, typename IndexType>
using AreaIntegral2D =
    datastructure::TriMatrix<PPoly, false, FloatType, IndexType>;

template <bool PPoly, typename FloatType, typename IndexType>
using EdgeIntegral2D =
    datastructure::TriMatrix<PPoly, true, FloatType, IndexType>;

/**
 * @brief Computes the 2D area and edge integrals over a polygonal cell without
 * requiring quadrature points of all monomials up to a fixed degree.
 *
 * This function calculates the integrals over a 2D polygonal cell for both area
 * and edges up to a given degree. It uses a recursive algorithm based on
 * monomial basis functions, avoiding the need for quadrature points. The result
 * is returned as a pair of `AreaIntegral2D` and `EdgeIntegral2D` objects. The
 * template parameter `PPoly` controls whether the calculations are restricted
 * to polynomial spaces up to a given degree in the sum of exponents of the
 * components.
 *
 * @tparam PPoly   Boolean template parameter indicating whether the polynomial
 * space is truncated. If true, the integrals are calculated for the space
 * \f$\mathbb P^k\f$ (polynomials up to degree `deg` \f$ x^i y^j \f$ where
 * \f$ i + j \leq \texttt{deg} \f$ ). If false, it considers all monomials in
 * \f$ \mathbb Q^k \f$.
 * @tparam FloatType  Floating point type (e.g., `float`, `double`) used for
 * calculations.
 * @tparam IndexType  Integer type used for indexing (e.g., `int`, `size_t`).
 *
 * @param[in] cell   The polygonal cell over which the integrals are computed.
 * The vertices of the cell are stored in the `vtxs` member of the `Cell2D`
 * object, which is a 2xN matrix where each column is the coordinate of a
 * vertex.
 * @param[in] deg    The maximum degree of monomials considered for the
 * integrals. The degree is incremented by one for both area and edge integrals
 * in the recursive calculations.
 *
 * @return A `std::pair` consisting of:
 * - `AreaIntegral2D`: The area integrals of monomials \f$ x^i y^j\f$ over the
 * cell, for \f$ i + j \leq \text{deg} \f$.
 * - `EdgeIntegral2D`: The edge integrals along each edge of the cell for the
 * same monomials.
 *
 * @note: The algorithm loops over each edge (formally each vertex, but in 2D
 * they are practically the same thing) and computes the relative edge integral.
 * We set the origin of the polygon as (0, 0, 0), thus the area integrals can be
 * computed by accumulating the edge integrals (without summing lower area
 * integrals terms)
 */
template <bool PPoly, typename FloatType, typename IndexType>
std::pair<AreaIntegral2D<PPoly, FloatType, IndexType>,
          EdgeIntegral2D<PPoly, FloatType, IndexType>>
integrateMonomialsQuadratureFree2D(const geometry::Cell2D<FloatType>& cell,
                                   IndexType deg) {
  constexpr FloatType Dim = 2.0;
  using AreaIntegral = AreaIntegral2D<PPoly, FloatType, IndexType>;
  using EdgeIntegral = EdgeIntegral2D<PPoly, FloatType, IndexType>;

  const IndexType n_vtxs = cell.vtxs().cols();
  const IndexType deg1 = deg + 1;
  AreaIntegral area_ints(deg1);
  EdgeIntegral edge_ints(deg1, n_vtxs);

  // avoid reallocation of caching buffer for monomial powers
  // at each loop it is fully over-written
  std::vector<std::array<FloatType, 2>> vxy(deg1);
  for (IndexType vi = 0; vi < n_vtxs; ++vi) {
    const FloatType x1 = cell.vtxs()(0, vi);
    const FloatType y1 = cell.vtxs()(1, vi);
    const FloatType x2 = cell.vtxs()(0, (vi + 1) % n_vtxs);
    const FloatType y2 = cell.vtxs()(1, (vi + 1) % n_vtxs);

    // components of unnormalized normal to the edge
    const FloatType y2y1 = y2 - y1;
    const FloatType x1x2 = x1 - x2;
    // length of the edge
    const FloatType dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
    // bi = signed distance as scalar product with outer normal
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
      // handle the monomial of the space P^k or Q^k
      const IndexType j_max = PPoly ? deg1 - i : deg1;
      for (IndexType j = 1; j < j_max; ++j) {
        const IndexType i_j = i + j;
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

template <bool PPoly, typename FloatType, typename IndexType>
using VolumeIntegral3D =
    datastructure::TetraTensor<false, false, FloatType, IndexType>;
template <bool PPoly, typename FloatType, typename IndexType>
using LowerIntegral3D =
    datastructure::TetraTensor<false, true, FloatType, IndexType>;

/**
 * @brief Computes the volume and lower-dimensional integrals over a 3D element
 * without quadrature.
 *
 * This function calculates volume integrals (`VolumeIntegral3D`) and
 * lower-dimensional integrals (`LowerIntegral3D`) for the given 3D element
 * using an analytical, quadrature-free approach. The calculations involve
 * evaluating integrals over edges and faces of the element using monomial
 * expansions up to a specified degree. The template allows handling different
 * configurations for polynomials of space \f$ \mathbb{P}^k \f$ or
 * \f$ \mathbb{Q}^k \f$ (`PPoly`)
 *
 * @tparam PPoly A boolean template parameter to indicate if the function is
 * using monomials of the space \f$ \mathbb{P}^k \f$. If true, the function
 * skips monomials where the sum of exponents is exceeding the degree.
 *
 * @tparam Pruning A boolean template parameter to indicate if the edge
 * pruning is applied. In order to apply it, it is necessary to assess
 * the topology of the cell and do suitable pre-computations.
 * TODO: which pre-computations?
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
 * vertexes, then edges, faces and finally volume. The center \f$ x_0 \f$ of the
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
std::pair<VolumeIntegral3D<PPoly, FloatType, IndexType>,
          LowerIntegral3D<PPoly, FloatType, IndexType>>
integrateMonomialsQuadratureFree3D(
    const geometry::Cell3D<FloatType, IndexType>& elem, IndexType deg) {
  const IndexType n_edges = elem.edges().size();
  const IndexType n_faces = elem.faces().size();
  const IndexType n_vtxs = elem.vtxs().cols();
  const IndexType deg1 = deg + 1;

  LowerIntegral3D<PPoly, FloatType, IndexType> I_edges(deg1, n_edges);
  LowerIntegral3D<PPoly, FloatType, IndexType> I_faces(deg1, n_faces);
  VolumeIntegral3D<PPoly, FloatType, IndexType> I_vol(deg1);

  std::vector<FloatType> ds_face(n_faces);
  std::vector<Point<FloatType, 3>> norm_faces(n_faces);
  for (IndexType fi = 0; fi < n_faces; ++fi) {
    const auto p1 = elem.vtxs().col(elem.faces()[fi][0]);
    const auto p2 = elem.vtxs().col(elem.faces()[fi][1]);
    const auto p3 = elem.vtxs().col(elem.faces()[fi][2]);

    const Point<FloatType, 3> v1 = p2 - p1;
    const Point<FloatType, 3> v2 = p3 - p1;

    Point<FloatType, 3> normal_vector = v1.cross(v2);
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
    const IndexType e1 = elem.edges()[ei][0];
    const IndexType e2 = elem.edges()[ei][1];
    const Point<FloatType, 3> x12 = elem.vtxs().col(e1) - elem.vtxs().col(e2);
    dij[ei] = x12.norm();

    const IndexType f1 = elem.getEdgeToFaces()[ei][0];
    const IndexType f2 = elem.getEdgeToFaces()[ei][1];

    // faces orings
    const Point<FloatType, 3> xF1 = elem.vtxs().col(
        Pruning ? elem.getFaceCenterIdx()[f1] : elem.faces()[f1][0]);
    const Point<FloatType, 3> xF2 = elem.vtxs().col(
        Pruning ? elem.getFaceCenterIdx()[f2] : elem.faces()[f2][0]);

    // normal to the current edge w.r.t. face 1 or 2
    // each edge `x12` is shared by exactly two faces `f1` and `f2` and it is
    // walked in opposites directions (when pointing towards the outer normal)
    const Point<FloatType, 3> normal_edge_1 = norm_faces[f1].cross(x12);
    const Point<FloatType, 3> normal_edge_2 = x12.cross(norm_faces[f2]);
    // signed distance w.r.t. face origin
    bi1[ei] =
        normal_edge_1.dot(elem.vtxs().col(e1) - xF1) / normal_edge_1.norm();
    bi2[ei] =
        normal_edge_2.dot(elem.vtxs().col(e1) - xF2) / normal_edge_2.norm();
  }

  // Now we compute the integrals by first iterating on all monomials
  // $x^i y^j z^k$
  // and for each monomial we start by computing the vertex integral, then
  // the edge, the face and finally the volume integral
  //
  // It follows a manual corner case handling for
  // (i == 0) || (j == 0) || (k == 0)
  // into four steps.
  // In this way we avoid putting an `if` clause in the tripled nested
  // loop, which is very costly (we reduce the computational cost of ~20%)

  const IndexType eii_max =
      Pruning ? elem.getEdgesToCompute().size() : elem.edges().size();

  // 0. Case i == 0 && j == 0 && k == 0
  for (IndexType eii = 0; eii < eii_max; ++eii) {
    const IndexType ei = Pruning ? elem.getEdgesToCompute()[eii] : eii;
    I_edges(0, 0, 0, ei) = dij[ei];
    const IndexType f1 = elem.getEdgeToFaces()[ei][0];
    I_faces(0, 0, 0, f1) += dij[ei] * bi1[ei] / 2.0;
    const IndexType f2 = elem.getEdgeToFaces()[ei][1];
    I_faces(0, 0, 0, f2) += dij[ei] * bi2[ei] / 2.0;
  }

  for (IndexType fi = 0; fi < n_faces; ++fi) {
    I_vol(0, 0, 0) += ds_face[fi] * I_faces(0, 0, 0, fi);
  }
  I_vol(0, 0, 0) /= 3.0;

  // 1. Case:
  // ((j == 0) && (k == 0)) || ((i == 0) && (k == 0)) || ((i == 0) && (j == 0))
  // A single for loop for handling the case where two of the three
  // indices are zero.
  for (IndexType l = 1; l < deg1; ++l) {
    const FloatType ijk1 = l + 1;
    const FloatType ijk2 = l + 2;
    const FloatType ijk3 = l + 3;
    for (IndexType eii = 0; eii < eii_max; ++eii) {
      const IndexType ei = Pruning ? elem.getEdgesToCompute()[eii] : eii;
      const Eigen::Vector<FloatType, 3> xF_edge =
          elem.vtxs().col(elem.edges()[ei][0]);
      const Eigen::Array<FloatType, 3, 1> x_other =
          elem.vtxs().col(elem.edges()[ei][1]);
      const Eigen::Array<FloatType, 3, 1> one = Point<FloatType, 3>::Ones();
      const Point<FloatType, 3> x_other_l = vmath::pow(x_other, l, one);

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
      const IndexType f1 = elem.getEdgeToFaces()[ei][0];
      const IndexType f2 = elem.getEdgeToFaces()[ei][1];
      I_faces(l, 0, 0, f1) += Ix_edge * bi1[ei] / ijk2;
      I_faces(l, 0, 0, f2) += Ix_edge * bi2[ei] / ijk2;
      I_faces(0, l, 0, f1) += Iy_edge * bi1[ei] / ijk2;
      I_faces(0, l, 0, f2) += Iy_edge * bi2[ei] / ijk2;
      I_faces(0, 0, l, f1) += Iz_edge * bi1[ei] / ijk2;
      I_faces(0, 0, l, f2) += Iz_edge * bi2[ei] / ijk2;
    }
    for (IndexType fi = 0; fi < n_faces; ++fi) {
      const Eigen::Vector<FloatType, 3> xF_face = elem.vtxs().col(
          Pruning ? elem.getFaceCenterIdx()[fi] : elem.faces()[fi][0]);
      const FloatType Ix_face =
          l * xF_face[0] * I_faces(l - 1, 0, 0, fi) / ijk2;
      const FloatType Iy_face =
          l * xF_face[1] * I_faces(0, l - 1, 0, fi) / ijk2;
      const FloatType Iz_face =
          l * xF_face[2] * I_faces(0, 0, l - 1, fi) / ijk2;
      I_faces(l, 0, 0, fi) += Ix_face;
      I_faces(0, l, 0, fi) += Iy_face;
      I_faces(0, 0, l, fi) += Iz_face;
      I_vol(l, 0, 0) += ds_face[fi] * I_faces(l, 0, 0, fi) / ijk3;
      I_vol(0, l, 0) += ds_face[fi] * I_faces(0, l, 0, fi) / ijk3;
      I_vol(0, 0, l) += ds_face[fi] * I_faces(0, 0, l, fi) / ijk3;
    }
  }

  // 2. Case:
  // (i == 0) || (j == 0) || (k == 0)
  // A double for loop for handling the case where one of the three
  // indices is zero.
  std::vector<FloatType> monomial_eval_ij0(elem.vtxs().cols());
  std::vector<FloatType> monomial_eval_i0k(elem.vtxs().cols());
  std::vector<FloatType> monomial_eval_0jk(elem.vtxs().cols());
  for (IndexType l1 = 1; l1 < deg1; ++l1) {
    const IndexType l2_max = PPoly ? deg1 - l1 : deg1;
    for (IndexType l2 = 1; l2 < l2_max; ++l2) {
      const IndexType ijk = l1 + l2;
      const FloatType ijk1 = ijk + 1;
      const FloatType ijk2 = ijk + 2;
      const FloatType ijk3 = ijk + 3;

      for (IndexType vi = 0; vi < n_vtxs; ++vi) {
        monomial_eval_ij0[vi] = vmath::pow(elem.vtxs()(0, vi), l1) *
                                vmath::pow(elem.vtxs()(1, vi), l2);
        monomial_eval_i0k[vi] = vmath::pow(elem.vtxs()(0, vi), l1) *
                                vmath::pow(elem.vtxs()(2, vi), l2);
        monomial_eval_0jk[vi] = vmath::pow(elem.vtxs()(1, vi), l1) *
                                vmath::pow(elem.vtxs()(2, vi), l2);
      }
      for (IndexType eii = 0; eii < eii_max; ++eii) {
        const IndexType ei = Pruning ? elem.getEdgesToCompute()[eii] : eii;
        const Eigen::Vector<FloatType, 3> xF_edge =
            elem.vtxs().col(elem.edges()[ei][0]);
        const IndexType x_other_idx = elem.edges()[ei][1];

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
        const IndexType f1 = elem.getEdgeToFaces()[ei][0];
        const IndexType f2 = elem.getEdgeToFaces()[ei][1];
        I_faces(l1, l2, 0, f1) += Ixy_edge * bi1[ei] / ijk2;
        I_faces(l1, l2, 0, f2) += Ixy_edge * bi2[ei] / ijk2;
        I_faces(l1, 0, l2, f1) += Ixz_edge * bi1[ei] / ijk2;
        I_faces(l1, 0, l2, f2) += Ixz_edge * bi2[ei] / ijk2;
        I_faces(0, l1, l2, f1) += Iyz_edge * bi1[ei] / ijk2;
        I_faces(0, l1, l2, f2) += Iyz_edge * bi2[ei] / ijk2;
      }
      for (IndexType fi = 0; fi < n_faces; ++fi) {
        const Eigen::Vector<FloatType, 3> xF_face = elem.vtxs().col(
            Pruning ? elem.getFaceCenterIdx()[fi] : elem.faces()[fi][0]);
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
        I_vol(l1, l2, 0) += ds_face[fi] * I_faces(l1, l2, 0, fi) / ijk3;
        I_vol(l1, 0, l2) += ds_face[fi] * I_faces(l1, 0, l2, fi) / ijk3;
        I_vol(0, l1, l2) += ds_face[fi] * I_faces(0, l1, l2, fi) / ijk3;
      }
    }
  }

  // 3. Case (i > 0) && (j > 0) && (k > 0)
  // A triple for loop for handling the case where all indices are different
  // from zero
  //
  // `monomial_eval` is completely over-written at each iteration, we allocate
  // it here to avoid reallocation (even if it breaks the minimum scope rule)
  std::vector<FloatType> monomial_eval(elem.vtxs().cols());
  for (IndexType i = 1; i < deg1; ++i) {
    const IndexType j_max = PPoly ? deg1 - i : deg1;
    for (IndexType j = 1; j < j_max; ++j) {
      const IndexType k_max = PPoly ? deg1 - i - j : deg1;
      for (IndexType k = 1; k < k_max; ++k) {
        const IndexType ijk = i + j + k;
        const FloatType ijk2 = ijk + 2;

        for (IndexType vi = 0; vi < n_vtxs; ++vi) {
          monomial_eval[vi] = vmath::pow(elem.vtxs()(0, vi), i) *
                              vmath::pow(elem.vtxs()(1, vi), j) *
                              vmath::pow(elem.vtxs()(2, vi), k);
        }

        for (IndexType eii = 0; eii < eii_max; ++eii) {
          const IndexType ei = Pruning ? elem.getEdgesToCompute()[eii] : eii;
          const Eigen::Vector<FloatType, 3> xF_edge =
              elem.vtxs().col(elem.edges()[ei][0]);
          FloatType I_edge_tmp = dij[ei] * monomial_eval[elem.edges()[ei][1]];
          I_edge_tmp += i * xF_edge[0] * I_edges(i - 1, j, k, ei);
          I_edge_tmp += j * xF_edge[1] * I_edges(i, j - 1, k, ei);
          I_edge_tmp += k * xF_edge[2] * I_edges(i, j, k - 1, ei);
          I_edge_tmp /= (ijk + 1);
          I_edges(i, j, k, ei) = I_edge_tmp;

          //
          const IndexType f1 = elem.getEdgeToFaces()[ei][0];
          I_faces(i, j, k, f1) += I_edge_tmp * bi1[ei] / ijk2;
          const IndexType f2 = elem.getEdgeToFaces()[ei][1];
          I_faces(i, j, k, f2) += I_edge_tmp * bi2[ei] / ijk2;
        }
        for (IndexType fi = 0; fi < n_faces; ++fi) {
          const Eigen::Vector<FloatType, 3> xF_face = elem.vtxs().col(
              Pruning ? elem.getFaceCenterIdx()[fi] : elem.faces()[fi][0]);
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

namespace internal {
template <typename FloatType, std::size_t Dim>
std::tuple<Eigen::Matrix<FloatType, -1, -1>, Eigen::Matrix<FloatType, -1, -1>,
           Eigen::Matrix<FloatType, Dim, -1>>
vandermondeDecomposition(std::size_t order) {
  const auto gl_rule = qrule::gmpGaussLegendreQuadrature(order + 1, 256);

  const std::size_t n_pts = vmath::pow(order + 1, Dim);
  const std::size_t n_monomials = vmath::binomial(order + Dim, Dim);

  Eigen::Matrix<FloatType, -1, -1> vandermondeT(n_monomials, n_pts);
  Eigen::Matrix<FloatType, Dim, -1> pts(Dim, n_pts);

  for (std::size_t j = 0; j < n_pts; ++j) {
    // write `j` in radix `order + 1` to find the cartesian index of the point
    std::size_t idx = j;
    for (std::size_t d = 0; d < Dim; ++d) {
      pts(d, j) = vmath::to<FloatType>(
          gl_rule.nodes[order - (idx % (order + 1))].point[0]);
      idx /= (order + 1);
    }
    for (std::size_t i = 0; i < n_monomials; ++i) {
      const auto exp = monomial::getMonomial<Dim, std::size_t>(i);
      FloatType monomial = 1;
      for (std::size_t d = 0; d < Dim; ++d) {
        monomial *= vmath::pow(pts(d, j), exp[d]);
      }
      vandermondeT(i, j) = monomial;
    }
  }
  Eigen::ColPivHouseholderQR<decltype(vandermondeT)> qr(vandermondeT);
  Eigen::Matrix<FloatType, -1, -1> Q = qr.householderQ();
  Eigen::Matrix<FloatType, -1, -1> R =
      qr.matrixQR().template triangularView<Eigen::Upper>();
  Eigen::VectorXi permutationIndices = qr.colsPermutation().indices();
  Eigen::Matrix<FloatType, -1, -1> R_truncated =
      R.block(0, 0, n_monomials, n_monomials);
  Eigen::Matrix<FloatType, Dim, -1> pts_truncated =
      pts(Eigen::placeholders::all, permutationIndices.head(n_monomials));

  return std::tie(Q, R_truncated, pts_truncated);
}
}  // namespace internal

template <typename FloatType, typename IndexType, std::size_t Dim>
qrule::QuadratureRule<FloatType, Dim> computeFrugalQuadrature(
    datastructure::SimplexDataView<Dim, true, FloatType, IndexType> integrals) {
  using MatrixType = Eigen::Matrix<FloatType, -1, -1>;
  using QRType = std::tuple<MatrixType, MatrixType, MatrixType>;
  static std::vector<QRType> s_vandermonde_collection;
  static std::vector<bool> s_vandermonde_collection_built;
  const std::size_t order = integrals.dim();
  if (s_vandermonde_collection.size() <= order) {
    s_vandermonde_collection.resize(order + 1);
    s_vandermonde_collection_built.resize(order + 1, false);
    s_vandermonde_collection_built[order] = true;
    s_vandermonde_collection[order] =
        internal::vandermondeDecomposition<FloatType, Dim>(order);
  }
  const auto& [Q, R, pts] = s_vandermonde_collection[order];
  const Eigen::Map<const Eigen::Vector<FloatType, -1>> integral_map(
      integrals.begin(), integrals.numel());
  assert(integrals.numel() == pts.cols());
  const Eigen::Vector<FloatType, -1> y =
      R.template triangularView<Eigen::Upper>().solve(Q.transpose() *
                                                      integral_map);

  qrule::QuadratureRule<FloatType, Dim> rule;
  rule.degree = order;
  for (int64_t i = 0; i < pts.cols(); ++i) {
    std::array<FloatType, Dim> pt;
    for (std::size_t d = 0; d < Dim; ++d) {
      pt[d] = pts(d, i);
    }
    rule.nodes.emplace_back(pt, y(i));
  }
  return rule;
}

}  // namespace qfree
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QFREE_HPP_
