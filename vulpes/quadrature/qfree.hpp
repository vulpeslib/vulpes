// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {

// forward declaration
namespace geometry {
template <typename FloatType, typename IndexType>
class Cell2D;
template <typename FloatType, typename IndexType>
class Cell3D;
template <
    std::size_t Dim,
    typename FloatType,
    typename IndexType,
    typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
using Cell = std::conditional_t<
    Dim == 2,
    Cell2D<FloatType, IndexType>,
    Cell3D<FloatType, IndexType>>;
}  // namespace geometry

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
std::pair<
    AreaIntegral2D<PPoly, FloatType, IndexType>,
    EdgeIntegral2D<PPoly, FloatType, IndexType>>
integrateMonomialsQFree2D(
    const geometry::Cell2D<FloatType, IndexType>& cell, IndexType deg);

///////////////////////////////////////////////////////////////////////////////
// 3D
///////////////////////////////////////////////////////////////////////////////

template <bool PPoly, typename FloatType, typename IndexType>
using VolumeIntegral3D =
    datastructure::TetraTensor<PPoly, false, FloatType, IndexType>;
template <bool PPoly, typename FloatType, typename IndexType>
using LowerIntegral3D =
    datastructure::TetraTensor<PPoly, true, FloatType, IndexType>;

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
 * the topology of the cell and do suitable pre-computations. The optimal choice
 * of pre-computations is an open problem. For more details on the algorithm see
 * Radley, Houston & Hubbard (2023). For an example heuristic see the Cell
 * class.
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
 * vertices, then edges, faces and finally volume. The center \f$ x_0 \f$ of the
 * entities defining the polyhedron is chosen to be a vertex of the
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
std::pair<
    VolumeIntegral3D<PPoly, FloatType, IndexType>,
    LowerIntegral3D<PPoly, FloatType, IndexType>>
integrateMonomialsQFree3D(
    const geometry::Cell3D<FloatType, IndexType>& elem, IndexType deg);

//////////////////////////////////////////////////////////////////////////////

extern template std::pair<
    AreaIntegral2D<true, double, int32_t>,
    EdgeIntegral2D<true, double, int32_t>>
integrateMonomialsQFree2D<true, double, int32_t>(
    const geometry::Cell2D<double, int32_t>& cell, int32_t deg);

extern template std::pair<
    AreaIntegral2D<false, double, int32_t>,
    EdgeIntegral2D<false, double, int32_t>>
integrateMonomialsQFree2D<false, double, int32_t>(
    const geometry::Cell2D<double, int32_t>& cell, int32_t deg);

extern template std::pair<
    VolumeIntegral3D<true, double, int32_t>,
    LowerIntegral3D<true, double, int32_t>>
integrateMonomialsQFree3D<true, true, double, int32_t>(
    const geometry::Cell3D<double, int32_t>& elem, int32_t deg);

extern template std::pair<
    VolumeIntegral3D<true, double, int32_t>,
    LowerIntegral3D<true, double, int32_t>>
integrateMonomialsQFree3D<true, false, double, int32_t>(
    const geometry::Cell3D<double, int32_t>& elem, int32_t deg);

extern template std::pair<
    VolumeIntegral3D<false, double, int32_t>,
    LowerIntegral3D<false, double, int32_t>>
integrateMonomialsQFree3D<false, true, double, int32_t>(
    const geometry::Cell3D<double, int32_t>& elem, int32_t deg);

extern template std::pair<
    VolumeIntegral3D<false, double, int32_t>,
    LowerIntegral3D<false, double, int32_t>>
integrateMonomialsQFree3D<false, false, double, int32_t>(
    const geometry::Cell3D<double, int32_t>& elem, int32_t deg);

template <
    bool PPoly,
    bool Pruning,
    std::size_t Dim,
    typename FloatType,
    typename IndexType>
auto integrateMonomialsQFree(
    const geometry::Cell<Dim, FloatType, IndexType>& elem, IndexType deg) {
  if constexpr (Dim == 2) {
    return integrateMonomialsQFree2D<PPoly, FloatType, IndexType>(elem, deg);
  } else if constexpr (Dim == 3) {
    return integrateMonomialsQFree3D<PPoly, Pruning, FloatType, IndexType>(
        elem, deg);
  } else {
    static_assert(Dim * 0 && "NotImplementedError");
  }
}

}  // namespace qfree
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QFREE_HPP_
