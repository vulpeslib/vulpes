// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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

#ifndef VULPES_QUADRATURE_SIMPLEX_HPP_
#define VULPES_QUADRATURE_SIMPLEX_HPP_

#include <gmp.h>
#include <gmpxx.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

/**
 * @brief Converts a barycentric quadrature rule to a Cartesian representation.
 *
 * This method transforms a quadrature rule defined in barycentric coordinates
 * of a `Dim`-dimensional simplex into Cartesian coordinates of a `(Dim -
 * 1)`-dimensional space.
 *
 * @tparam T The data type of the coordinates and weights (e.g., `float`,
 * `double`).
 * @tparam Dim The dimension of the barycentric simplex (must be > 2).
 * @param rule_bary The input quadrature rule in barycentric coordinates.
 * @return The quadrature rule in Cartesian coordinates for `(Dim - 1)`
 * dimensions.
 */
template <typename T, std::size_t Dim>
QuadratureRule<T, Dim - 1> baricentrycToCartesian(
    const QuadratureRule<T, Dim>& rule_bary) {
  static_assert(Dim > 2);
  QuadratureRule<T, Dim - 1> rule;
  rule.degree = rule_bary.degree;
  rule.nodes.reserve(rule_bary.nodes.size());
  // volume of n-simplex = |det(A)| / n!
  // where the columns of A are the difference of the vertices with respect to
  // the first vertex. |det(A)| = 1 for the unit orthogonal simplex.
  // We multiply by 2^n for rescaling in [-1, 1]^n
  mpf_class weight0 = mpq_class(
      (1U << (Dim - 1)), vmath::factorial(static_cast<uint32_t>(Dim - 1)));
  for (const auto& node : rule_bary.nodes) {
    rule.nodes.emplace_back();
    rule.nodes.back().weight = node.weight * weight0;
    for (std::size_t d = 0; d < (Dim - 1); ++d) {
      // matvec with matrix of vertices
      // we assume that the vertices are zero and the versors
      // then we apply a homotety and a translation
      rule.nodes.back().point[d] = node.point[d + 1] * T(2) - T(1);
    }
  }
  return rule;
}

/**
 * @brief Generates Grundamm-Moller quadrature rules in barycentric coordinates.
 *
 * Computes a arbitrary-precision quadrature rule for a `Dim`-dimensional
 * simplex using the Grundamm-Moller method. The rules are defined in
 * barycentric coordinates. The weights may be negative.
 *
 * A. Grundmann, H. M. Moller, 'Invariant integration formulas for the n-simplex
 * by combinatorial methods', SIAM J. Number. Anal. 15, 282-290 (1978),
 * [DOI 10.1137/0715019](https://doi.org/10.1137/0715019).
 *
 * @tparam Dim The dimension of the simplex (e.g., 2 for triangles, 3 for
 * tetrahedra).
 * @param deg The degree of the quadrature rule (must be odd; will be adjusted
 * if even).
 * @param precision The precision used for arbitrary-precision computations (in
 * bits).
 * @return A arbitrary-precision quadrature rule in barycentric coordinates for
 * a
 * `(dim + 1)`-dimensional simplex.
 */
template <std::size_t Dim>
QuadratureRule<mpf_class, Dim + 1> mpfGrundammMoellerQuadrature(
    std::size_t deg, std::size_t precision) {
  mpf_set_default_prec(precision);
  // works only for odd degree
  if (deg % 2 == 0) {
    deg++;
  }
  std::size_t order = (deg - 1) / 2;
  // pre-compute exponents of monomial of order up to `order` (grouped by order)
  // this implementation is rather wastfull in terms of computations but it
  // is not recursive, moreover, it should be easier to understand
  using MonomialGroup = std::vector<std::array<std::size_t, Dim + 1>>;
  std::vector<MonomialGroup> ordered_exponents(order + 1);
  for (std::size_t i = 0; i < vmath::upow(order + 1, Dim + 1); ++i) {
    std::array<std::size_t, Dim + 1> exponent;
    std::size_t idx = i;
    std::size_t sum = 0;
    // write `i` in radix `order + 1`
    for (std::size_t d = 0; d < Dim + 1; ++d) {
      std::size_t digit = idx % (order + 1);
      idx /= (order + 1);
      exponent[d] = digit;
      sum += digit;
    }
    // we are generating the cartesian product, skip if order too high
    if (sum > order) {
      continue;
    }
    ordered_exponents[sum].push_back(exponent);
  }
  // compute rule
  QuadratureRule<mpf_class, Dim + 1> rule_barycentric;
  rule_barycentric.degree = deg;
  for (std::size_t i = 0; i < order + 1; ++i) {
    const mpq_class num =
        vmath::pow1(i) * vmath::upow(mpz_class(deg + Dim - 2 * i), deg);
    const mpq_class den =
        (vmath::upow(mpz_class(2), 2 * order) * vmath::factorial(mpz_class(i)) *
         vmath::factorial(mpz_class(deg + Dim - i)));
    mpq_class weight = num / den;
    weight.canonicalize();

    std::array<mpf_class, Dim + 1> node;
    for (const auto& exponent : ordered_exponents[order - i]) {
      for (std::size_t d = 0; d < Dim + 1; ++d) {
        node[d] = mpq_class(2 * exponent[d] + 1, deg + Dim - 2 * i);
      }
      rule_barycentric.nodes.emplace_back(node, weight);
    }
  }

  // normalize weights
  mpf_class weights_sum = 0.0;
  for (const auto& node : rule_barycentric.nodes) {
    weights_sum += node.weight;
  }
  for (auto& node : rule_barycentric.nodes) {
    node.weight /= weights_sum;
  }

  return rule_barycentric;
}

/**
 * @brief Number of precomputed quadrature rules for triangles.
 */
static inline constexpr std::size_t num_triangle_tabled_rules = 20;
/**
 * @brief Retrieves a precomputed quadrature rule for a triangle.
 *
 * Provides quadrature rule for the triangles for a
 * specified degree. We employ Witherden and Vincent with 38 digits apart for
 * degree 3 where we employ Hillion I with 17 digits
 *
 * @param deg The degree of the quadrature rule (up to 20).
 * @return A reference to the precomputed quadrature rule.
 */
const QuadratureRule<mpf_class, 2>& getTriangleTabledQuadrature(
    std::size_t deg);
/**
 * @brief Number of precomputed quadrature rules for tetrahedra.
 */
static inline constexpr std::size_t num_tetrahedron_tabled_rules = 20;
/**
 * @brief Retrieves a precomputed quadrature rule for a tetrahedron.
 *
 * Provides quadrature rules for a tetrahedra for a
 * specified degree. We employ Jaskowiec and Sukumar with 20 digits
 *
 * @param deg The degree of the quadrature rule (up to 20).
 * @return A reference to the precomputed quadrature rule.
 */
const QuadratureRule<mpf_class, 3>& getTetrahedronTabledQuadrature(
    std::size_t deg);

}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_SIMPLEX_HPP_
