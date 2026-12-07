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

#ifndef VULPES_POLYNOMIALS_NDPOLYNOMIAL_HPP_
#define VULPES_POLYNOMIALS_NDPOLYNOMIAL_HPP_

#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/polynomials/polynomial2d.hpp"
#include "vulpes/polynomials/polynomial3d.hpp"

namespace vulpes {
namespace polynomial {

/**
 * @brief wrapper for dense polynomials in 1D, 2D and 3D
 */
template <
    typename T,
    std::size_t Dim,
    bool IsSpaceP = true,
    typename = std::enable_if_t<(Dim < 4)>>
using NdPolynomial = std::conditional_t<
    Dim == 1,
    Polynomial<T>,
    std::conditional_t<
        Dim == 2,
        Polynomial2D<T, IsSpaceP>,
        Polynomial3D<T, IsSpaceP>>>;

}  // namespace polynomial
}  // namespace vulpes

#endif  // VULPES_POLYNOMIALS_NDPOLYNOMIAL_HPP_
