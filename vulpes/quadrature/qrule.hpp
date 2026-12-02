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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_QUADRATURE_QRULE_HPP_
#define VULPES_QUADRATURE_QRULE_HPP_

#include <array>
#include <cstddef>
#include <vector>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

/**
 * @struct QuadraturePoint
 * @brief Represents a single quadrature point in a specified dimension.
 *
 * A quadrature point consists of its coordinates and an associated weight used
 * for numerical integration.
 *
 * @tparam T The data type for the coordinates and weight (e.g., `float`,
 * `double`).
 * @tparam Dim The spatial dimension of the quadrature point.
 */
template <typename T, std::size_t Dim>
struct QuadraturePoint {
  /// Coordinates of the quadrature point in `Dim` dimensions.
  std::array<T, Dim> point;
  /// Weight of the quadrature point for integration.
  T weight;
};

/**
 * @struct QuadratureRule
 * @brief Represents a quadrature rule consisting of a set of points and
 * associated weights.
 *
 * A quadrature rule is used to approximate integrals over a domain. It contains
 * a collection of quadrature points, each with a coordinate and a weight, and
 * the polynomial degree of accuracy.
 *
 * @tparam T The data type for the coordinates and weights (e.g., `float`,
 * `double` or `mpf_float`).
 * @tparam Dim The spatial dimension of the quadrature rule.
 */
template <typename T, std::size_t Dim>
struct QuadratureRule {
  /// List of quadrature points.
  std::vector<QuadraturePoint<T, Dim>> nodes;
  /// Polynomial degree of accuracy of the rule.
  std::size_t degree = 0;
};

/**
 * @typedef QuadratureRule1D
 * @brief Alias for a 1-dimensional quadrature rule.
 *
 * @tparam T The data type for the quadrature rule.
 */
template <typename T>
using QuadratureRule1D = QuadratureRule<T, 1>;

/**
 * @brief Casts a quadrature rule from one data type to another.
 *
 * Converts a quadrature rule's weights and points from one data type to
 * another, while preserving the rule's degree and structure. This is useful for
 * adapting rules to different precision levels (e.g., from `float` to `double`
 * or vice versa). The cast is done via `vmath::to<U, V>`, thus the typing must
 * be supported by that function
 *
 * @tparam V The target data type for the weights and points.
 * @tparam U The source data type for the weights and points.
 * @tparam Dim The spatial dimension of the quadrature rule.
 * @param rule_src The input quadrature rule to be cast.
 * @return A new quadrature rule with the weights and points converted to type
 * `V`.
 */
template <typename V, typename U, std::size_t Dim>
QuadratureRule<V, Dim> castRule(const QuadratureRule<U, Dim>& rule_src) {
  QuadratureRule<V, Dim> rule_dst;
  rule_dst.degree = rule_src.degree;
  rule_dst.nodes.reserve(rule_src.nodes.size());
  for (const auto& node : rule_src.nodes) {
    rule_dst.nodes.emplace_back();
    rule_dst.nodes.back().weight = vmath::to<V>(node.weight);
    for (std::size_t d = 0; d < Dim; ++d) {
      rule_dst.nodes.back().point[d] = vmath::to<V>(node.point[d]);
    }
  }
  return rule_dst;
}
}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QRULE_HPP_
