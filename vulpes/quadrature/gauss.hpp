// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GdimU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT AdimY WARRAdimTY; without even the implied warranty of
// MERCHAdimTABILITY or FITdimESS FOR A PARTICULAR PURPOSE. See the GdimU
// General Public License for more details.
//
// You should have received a copy of the GdimU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_QUADRATURE_GAUSS_HPP_
#define VULPES_QUADRATURE_GAUSS_HPP_

#include <gmpxx.h>

#include <cstddef>

#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

/// Alias for 1D quadrature rule using `mpf_class` for arbitrary-precision
/// arithmetic.
using QuadratureRule1Dmp = QuadratureRule1D<mpf_class>;

/**
 * @brief Computes a Gauss-Legendre quadrature rule with arbitrary precision.
 *
 * Generates \(n\) nodes and weights for integrating functions on \([-1, 1]\)
 * using Gauss-Legendre quadrature, exact for polynomials up to degree \(2n-1\).
 * Leverages arbitrary-precision arithmetic to ensure accuracy for large \(n\).
 *
 * ### Key Steps:
 * - **Legendre Polynomials:** Computes the Legendre polynomial \(P_n(x)\) and
 * its derivative \(P_n'(x)\) exactly using arbitrary precision rationals.
 * - **Root Finding:** Uses Newton's method to refine nodes (roots of
 * \(P_n(x)\)) to the desired precision using arbitray precision floats.
 * - **Symmetry:** Exploits symmetry to compute only half the nodes and weights.
 * - **Odd \(n\):** Handles the central node separately if \(n\) is odd.
 *
 * @param n Number of quadrature points (\(n \geq 1\)).
 * @param precision Bit precision for computations (default: 256 bits).
 * @return A 1D quadrature rule with nodes and weights.
 */
QuadratureRule1Dmp gmpGaussLegendreQuadrature(std::size_t n,
                                              std::size_t precision = 256);

/**
 * @brief Generates a Gauss-Lobatto quadrature rule in 1D with arbitrary-precision
 * arithmetic.
 *
 * Gauss-Lobatto quadrature is a variant of Gauss quadrature that includes the
 * endpoints of the interval \([-1, 1]\) as nodes. It is exact for polynomials
 * up to degree \(2n-3\). The nodes and weights are calculated using arbitrary
 * precision.
 *
 * ### Key Steps:
 * - **Legendre Polynomials:** Computes the Legendre polynomial \(P_n'(x)\) and
 * its derivative \(P_n''(x)\) exactly using arbitrary precision rationals.
 * - **Root Finding:** Uses Newton's method to refine nodes to the desired
 * precision using arbitray precision floats.
 * - **Symmetry:** Exploits symmetry to compute only half the nodes and weights.
 * - **Odd \(n\):** Handles the central node separately if \(n\) is odd.
 *
 * @param n The number of quadrature points.
 * @param precision The bit precision for arbitrary-precision arithmetic.
 * Defaults to 256 bits.
 * @return A arbitrary-precision 1D quadrature rule.
 */
QuadratureRule1Dmp gmpGaussLobattoQuadrature(std::size_t n,
                                             std::size_t precision = 256);

/**
 * @brief Constructs a tensor-product quadrature rule from a 1D quadrature rule.
 *
 * This function generates a multidimensional quadrature rule by creating the
 * tensor product of a given 1D quadrature rule. The weights are computed as the
 * product of the weights from the 1D rule, and the points are determined by
 * interpreting the multidimensional indices.
 *
 * @tparam dim The number of dimensions (tensor rank). Must be compile-time
 * constant.
 * @tparam T The type of weights and points, typically a floating-point or
 * arbitrary-precision type.
 * @param rule1d A 1D quadrature rule to be used as the base for the tensor
 * product.
 * @return A tensor-product quadrature rule of type `QuadratureRule<T, dim>`.
 *
 */
template <std::size_t dim, typename T>
QuadratureRule<T, dim> buildTensorQuadrature(
    const QuadratureRule1D<T>& rule1d) {
  if constexpr (dim == 1) {
    return rule1d;
  }
  QuadratureRule<T, dim> rule;
  const std::size_t size_1d = rule1d.nodes.size();
  const std::size_t size_nd = vmath::upow(size_1d, dim);
  rule.nodes.resize(size_nd);
  for (std::size_t i = 0; i < size_nd; ++i) {
    rule.nodes[i].weight = T(1);
    // this is like writing `i` in radix `size_1d`
    std::size_t idx = i;
    for (std::size_t d = 0; d < dim; ++d) {
      std::size_t digit = idx % size_1d;
      idx /= size_1d;
      rule.nodes[i].weight *= rule1d.nodes[digit].weight;
      rule.nodes[i].point[d] = rule1d.nodes[digit].point[0];
    }
  }
  return rule;
}

}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_GAUSS_HPP_
