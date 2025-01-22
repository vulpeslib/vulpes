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

#ifndef VULPES_FE_FE_POLYS_HPP_
#define VULPES_FE_FE_POLYS_HPP_

#include <unordered_map>

#include <Eigen/Dense>

#include "vulpes/polynomials/sparse_polynomial.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim>
struct FePoly {
  using PolynomialFunc =
      polynomial::SparsePolynomial<Dim, std::size_t, double, false>;
  using PolynomialExprVal = Eigen::Matrix<PolynomialFunc, -1, -1>;
  std::unordered_map<std::string, PolynomialExprVal> m_cache_polynomial_expr;
};

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_POLYS_HPP_
