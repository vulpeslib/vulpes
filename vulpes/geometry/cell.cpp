// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include "vulpes/geometry/cell.hpp"

namespace vulpes {
namespace geometry {

template struct Cell2D<float>;
template struct Cell2D<double>;

template struct Cell3D<float, int32_t>;
template struct Cell3D<double, int32_t>;
template struct Cell3D<float, uint32_t>;
template struct Cell3D<double, uint32_t>;
template struct Cell3D<float, int64_t>;
template struct Cell3D<double, int64_t>;
template struct Cell3D<float, uint64_t>;
template struct Cell3D<double, uint64_t>;

}  // namespace geometry
}  // namespace vulpes
