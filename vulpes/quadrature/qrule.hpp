// ------------------------------------------------------------------------------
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
template <typename T, std::size_t dim>
struct QuadraturePoint {
  std::array<T, dim> point;
  T weight;
};

template <typename T, std::size_t dim>
struct QuadratureRule {
  std::vector<QuadraturePoint<T, dim>> nodes;
  std::size_t degree;
};

template <typename T>
using QuadratureRule1D = QuadratureRule<T, 1>;

template <typename T>
using QuadratureRule2D = QuadratureRule<T, 2>;

template <typename T>
using QuadratureRule3D = QuadratureRule<T, 3>;

template <typename V, typename U, std::size_t dim>
QuadratureRule<V, dim> castRule(const QuadratureRule<U, dim>& rule_src) {
  QuadratureRule<V, dim> rule_dst;
  rule_dst.degree = rule_src.degree;
  rule_dst.nodes.reserve(rule_src.nodes.size());
  for (const auto& node : rule_src.nodes) {
    rule_dst.nodes.emplace_back();
    rule_dst.nodes.back().weight = vmath::to<U, V>(node.weight);
    for (std::size_t d = 0; d < dim; ++d)
      rule_dst.nodes.back().point[d] = vmath::to<U, V>(node.point[d]);
  }
  return rule_dst;
}
}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QRULE_HPP_