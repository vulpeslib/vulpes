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

#include "vulpes/datastructure/tensor.hpp"

#include <cstdint>

namespace vulpes {
namespace datastructure {
template class TriMatrix<true, true, double, uint32_t>;
template class TriMatrix<true, false, double, uint32_t>;
template class TriMatrix<false, true, double, uint32_t>;
template class TriMatrix<false, false, double, uint32_t>;

template class TetraTensor<true, true, double, uint32_t>;
template class TetraTensor<true, false, double, uint32_t>;
template class TetraTensor<false, true, double, uint32_t>;
template class TetraTensor<false, false, double, uint32_t>;
}  // namespace datastructure
}  // namespace vulpes
