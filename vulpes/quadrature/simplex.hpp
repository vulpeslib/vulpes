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

namespace vulpes {
namespace qrule {

template <typename T, std::size_t dim>
QuadratureRule<T, dim> grundammMoeller(std::size_t deg) {
  // works only for odd degree
  if (deg % 2 == 0) deg++;
  std::size_t order = (deg - 1) / 2;
  // pre-compute exponents of monomial of order up to `order` (grouped by order)
  std::vector<std::vector<std::array<std::size_t, dim>>> ordered_exponents(
      order + 1);
  for (std::size_t i = 0; i < upow(order, dim); ++i) {
    std::array<std::size_t, dim> exponent;
    std::size_t idx = i;
    std::size_t sum = 0;
    // write `i` in radix `order`
    for (std::size_t d = 0; d < dim; ++d) {
      std::size_t digit = idx % order;
      idx /= order;
      exponent[d] = digit;
      sum += digit;
    }
    // we are generating the cartesian product, skip if order too high
    if (sum > order) continue;
    ordered_exponents[sum].push_back(exponent);
  }
  // compute rule
  QuadratureRule<T, dim> rule;
  rule.degree = deg;
  for (std::size_t i = 0; i <= order; ++i) {
    mpq_class num = (1 - 2 * (i % 2)) * upow(mpq_class(deg + dim - 2 * i), deg);
    mpq_class den = (upow(mpq_class(2), 2 * order) * factorial(mpq_class(i)) *
                     factorial(mpq_class(deg + dim - i)));
    mpq_class weight = num / den;

    std::array<T, dim> node;
    for (const auto &exponent : ordered_exponents[order - i]) {
      for (std::size_t d = 0; d < dim; ++d) {
        node[d] = mpq_class(2 * exponent[d] + 1, deg + dim - 2 * i);
      }
      rule.nodes.emplace_back(node, weight);
    }
  }

  // normalize weights
  T weights_sum = 0.0;
  for (const auto &node : rule.nodes) weights_sum += node.weight;
  for (auto &node : rule.nodes) node.weight /= weights_sum;

  // rescale in (-1, -1) (-1, 1) (1, -1)
  // TODO
  return rule;
}

}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_SIMPLEX_HPP_