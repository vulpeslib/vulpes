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

#ifndef VULPES_QUADRATURE_QRULE_HPP_
#define VULPES_QUADRATURE_QRULE_HPP_

#include <array>
#include <cstddef>
#include <vector>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {
template <typename T, std::size_t N>
struct QuadraturePoint {
  std::array<T, N> point;
  T weight;
};

template <typename T, std::size_t N>
struct QuadratureRule {
  std::vector<QuadraturePoint<T, N>> nodes;
  std::size_t degree;
};

template <typename T>
using QuadratureRule1D = QuadratureRule<T, 1>;

template <typename T>
using QuadratureRule2D = QuadratureRule<T, 2>;

template <typename T>
using QuadratureRule3D = QuadratureRule<T, 3>;

template <typename U, typename V, std::size_t N>
QuadratureRule<V, N> castRule(const QuadratureRule<U, N>& rule_src) {
  QuadratureRule<V, N> rule_dst;
  rule_dst.degree = rule_src.degree;
  rule_dst.nodes.reserve(rule_src.nodes.size());
  for(const auto &node : rule_src.nodes) {
    rule_dst.nodes.emplace_back();
    rule_dst.nodes.back().weight = vmath::to<U, V>(node.weight);
    for(std::size_t d = 0; d < N; ++d)
      rule_dst.nodes.back().point[d] = vmath::to<U, V>(node.point[d]);
  }
  return rule_dst;
}

template <typename T, std::size_t N>
QuadratureRule<T, N> makeTensorQuadrature(const QuadratureRule1D<T>& rule1d) {
  static_assert(N > 1, "Tensor quadrature is only defined for N > 1");
  QuadratureRule<T, N> rule;
  const std::size_t size_1d = rule1d.nodes.size();
  const std::size_t size_nd = vmath::upow(size_1d, N);
  rule.nodes.resize(size_nd);
  for (std::size_t i = 0; i < size_nd; ++i) {
    std::array<std::size_t, N> base_digit;
    rule.nodes[i].weight = T(1);
    // this is like writing `i` in radix `size_1d`
    std::size_t idx = i;
    for (std::size_t d = 0; d < N; ++d) {
      std::size_t digit = idx % size_1d;
      idx /= size_1d;
      rule.nodes[idx].weight *= rule1d.nodes[digit].weight;
      rule.nodes[idx].point[d] = rule1d.nodes[digit].point[0];
    }
  }
  return rule;
}
}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QRULE_HPP_