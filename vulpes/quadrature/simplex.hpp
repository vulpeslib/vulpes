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

#ifndef VULPES_QUADRATURE_SIMPLEX_HPP_
#define VULPES_QUADRATURE_SIMPLEX_HPP_

#include <gmpxx.h>

#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

template <typename T, std::size_t dim>
QuadratureRule<T, dim - 1> baricentrycToCartesian(
    const QuadratureRule<T, dim> &rule_bary) {
  static_assert(dim > 2);
  QuadratureRule<T, dim - 1> rule;
  rule.degree = rule_bary.degree;
  rule.nodes.reserve(rule_bary.nodes.size());
  // volume of n-simplex = |det(A)| / n!
  // where the columns of A are the difference of the vertexes with respect to
  // the first vertex. |det(A)| = 1 for the unit ortogonal simplex.
  // We multiply by 2^n for rescaling in [-1, 1]^n
  mpf_class weight0 =
      mpq_class((1U << (dim - 1)), vmath::factorial<uint32_t>(dim - 1U));
  for (auto &node : rule_bary.nodes) {
    rule.nodes.emplace_back();
    rule.nodes.back().weight = node.weight * weight0;
    for (std::size_t d = 0; d < (dim - 1); ++d) {
      // matvec with matrix of vertices
      // we assume that the vertexes are zero plus the versors
      // then we apply a homotety and a translation
      rule.nodes.back().point[d] = node.point[d + 1] * T(2) - T(1);
    }
  }
  return rule;
}

template <typename T, std::size_t dim>
QuadratureRule<T, dim + 1> buildGrundammMoeller(std::size_t deg) {
  // works only for odd degree
  if (deg % 2 == 0) deg++;
  std::size_t order = (deg - 1) / 2;
  // pre-compute exponents of monomial of order up to `order` (grouped by order)
  // this implementation is rather wastfull in terms of computations but it
  // is not recursive, moreover, it should be easier to understand
  using MonomialGroup = std::vector<std::array<std::size_t, dim + 1>>;
  std::vector<MonomialGroup> ordered_exponents(order + 1);
  for (std::size_t i = 0; i < vmath::upow(order + 1, dim + 1); ++i) {
    std::array<std::size_t, dim + 1> exponent;
    std::size_t idx = i;
    std::size_t sum = 0;
    // write `i` in radix `order + 1`
    for (std::size_t d = 0; d < dim + 1; ++d) {
      std::size_t digit = idx % (order + 1);
      idx /= (order + 1);
      exponent[d] = digit;
      sum += digit;
    }
    // we are generating the cartesian product, skip if order too high
    if (sum > order) continue;
    ordered_exponents[sum].push_back(exponent);
  }
  // compute rule
  QuadratureRule<T, dim + 1> rule_barycentric;
  rule_barycentric.degree = deg;
  for (std::size_t i = 0; i < order + 1; ++i) {
    mpq_class num =
        (1 - 2 * (int64_t(i) % 2)) * vmath::upow(mpz_class(deg + dim - 2 * i), deg);
    mpq_class den = (vmath::upow(mpz_class(2), 2 * order) *
                     vmath::factorial(mpz_class(i)) * vmath::factorial(mpz_class(deg + dim - i)));
    mpq_class weight = num / den;
    weight.canonicalize();

    std::array<T, dim + 1> node;
    for (const auto &exponent : ordered_exponents[order - i]) {
      for (std::size_t d = 0; d < dim + 1; ++d) {
        node[d] = mpq_class(2 * exponent[d] + 1, deg + dim - 2 * i);
      }
      rule_barycentric.nodes.emplace_back(node, weight);
    }
  }

  // normalize weights
  T weights_sum = 0.0;
  for (const auto &node : rule_barycentric.nodes) weights_sum += node.weight;
  for (auto &node : rule_barycentric.nodes) {
    node.weight /= weights_sum;
  }

  return rule_barycentric;
}

// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_01_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_02_F64;
// extern QuadratureRule<double, 2> RULE_TRI_HILLION_REFINED_03_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_04_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_05_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_06_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_07_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_08_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_09_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_10_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_11_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_12_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_13_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_14_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_15_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_16_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_17_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_18_F64;
// extern QuadratureRule<double, 2> RULE_TRI_WITHERDEN_VINCENT_19_F64;

// extern QuadratureRule<double, 3> RULE_TET_WITHERDEN_VINCENT_01_F64;

}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_SIMPLEX_HPP_