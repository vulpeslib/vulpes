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

#ifndef VULPES_UTILS_MACROS_HPP_
#define VULPES_UTILS_MACROS_HPP_

/**
 * @def VULPES_ALWAYS_INLINE
 * @brief Force the compiler to inline the annotated function.
 */
#define VULPES_ALWAYS_INLINE __attribute__((always_inline))

/**
 * @def VULPES_LIKELY
 * @brief Branch hint: `x` is expected to evaluate to true.
 */
#define VULPES_LIKELY(x) (__builtin_expect(!!(x), 1))
/**
 * @def VULPES_UNLIKELY
 * @brief Branch hint: `x` is expected to evaluate to false.
 */
#define VULPES_UNLIKELY(x) (__builtin_expect(!!(x), 0))

#endif  // VULPES_UTILS_MACROS_HPP_
