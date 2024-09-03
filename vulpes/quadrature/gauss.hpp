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

#ifndef VULPES_QUADRATURE_GAUSS_HPP_
#define VULPES_QUADRATURE_GAUSS_HPP_

#include <gmpxx.h>

#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace qrule {

using QuadratureRule1Dmp = QuadratureRule1D<mpf_class>;

QuadratureRule1Dmp gmpGaussLegendreQuadrature(std::size_t n,
                                              std::size_t precision = 256);

QuadratureRule1Dmp gmpGaussLobattoQuadrature(std::size_t n,
                                             std::size_t precision = 256);

}  // namespace gauss
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_GAUSS_HPP_