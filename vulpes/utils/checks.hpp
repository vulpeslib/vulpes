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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_UTILS_CHECKS_HPP_
#define VULPES_UTILS_CHECKS_HPP_

namespace vulpes {
namespace vutils {
namespace internal {
// Unused on purpose: its static_assert body runs at compile time regardless
// of whether the function is ever called.
static void checks();
}  // namespace internal
}  // namespace vutils
}  // namespace vulpes

#endif  // VULPES_UTILS_CHECKS_HPP_
