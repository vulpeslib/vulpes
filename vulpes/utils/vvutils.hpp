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

#ifndef VULPES_UTILS_VVUTILS_HPP_
#define VULPES_UTILS_VVUTILS_HPP_

#include <algorithm>
#include <ostream>
#include <vector>
#include <iterator>

namespace vulpes {
template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& v) {
  std::copy(v.begin(), v.end(), std::ostream_iterator<T>(os, ", "));
  os << "\n";
  return os;
}

namespace vutils {
template <typename T, typename IndexType>
std::vector<T> slice(
    const std::vector<T>& source, const std::vector<IndexType>& indices) {
  std::vector<T> result;
  result.reserve(indices.size());
  for (size_t index : indices) {
    result.push_back(source[index]);
  }
  return result;
}

}  // namespace vutils
}  // namespace vulpes

#endif  // VULPES_UTILS_VVUTILS_HPP_
