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

using QuadratureRule1Dmp = QuadratureRule1D<mpf_class>;

QuadratureRule1Dmp gmpGaussLegendreQuadrature(std::size_t n,
                                              std::size_t precision = 256);

QuadratureRule1Dmp gmpGaussLobattoQuadrature(std::size_t n,
                                             std::size_t precision = 256);

template <std::size_t dim, typename T>
QuadratureRule<T, dim> buildTensorQuadrature(
    const QuadratureRule1D<T>& rule1d) {
  static_assert(dim > 1, "Tensor quadrature is only defined for dim > 1");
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
