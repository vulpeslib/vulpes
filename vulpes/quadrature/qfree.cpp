// ----------------------------------------------------------------------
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
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include "vulpes/quadrature/qfree.hpp"

#include <utility>

namespace vulpes {
namespace qfree {

template std::pair<
    AreaIntegral2D<true, double, uint32_t>,
    EdgeIntegral2D<true, double, uint32_t>>
integrateMonomialsQuadratureFree2D<true, double, uint32_t>(
    const geometry::Cell2D<double>& cell, uint32_t deg);

template std::pair<
    AreaIntegral2D<false, double, uint32_t>,
    EdgeIntegral2D<false, double, uint32_t>>
integrateMonomialsQuadratureFree2D<false, double, uint32_t>(
    const geometry::Cell2D<double>& cell, uint32_t deg);

template std::pair<
    VolumeIntegral3D<true, double, uint32_t>,
    LowerIntegral3D<true, double, uint32_t>>
integrateMonomialsQuadratureFree3D<true, true, double, uint32_t>(
    const geometry::Cell3D<double, uint32_t>& elem, uint32_t deg);

template std::pair<
    VolumeIntegral3D<true, double, uint32_t>,
    LowerIntegral3D<true, double, uint32_t>>
integrateMonomialsQuadratureFree3D<true, false, double, uint32_t>(
    const geometry::Cell3D<double, uint32_t>& elem, uint32_t deg);

template std::pair<
    VolumeIntegral3D<false, double, uint32_t>,
    LowerIntegral3D<false, double, uint32_t>>
integrateMonomialsQuadratureFree3D<false, true, double, uint32_t>(
    const geometry::Cell3D<double, uint32_t>& elem, uint32_t deg);

template std::pair<
    VolumeIntegral3D<false, double, uint32_t>,
    LowerIntegral3D<false, double, uint32_t>>
integrateMonomialsQuadratureFree3D<false, false, double, uint32_t>(
    const geometry::Cell3D<double, uint32_t>& elem, uint32_t deg);

}  // namespace qfree
}  // namespace vulpes
