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
#include <iterator>
#include <ostream>
#include <vector>

namespace vulpes {
template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& v) {
  std::copy(v.begin(), v.end(), std::ostream_iterator<T>(os, ", "));
  os << "\n";
  return os;
}

template <typename T, std::size_t N>
std::ostream& operator<<(std::ostream& os, const std::array<T, N>& v) {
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

template <typename Tuple, typename Func, std::size_t... Is>
void for_each_impl(Tuple&& tuple, Func&& func, std::index_sequence<Is...>) {
  (func(std::get<Is>(tuple)), ...);  // Fold expression (C++17)
}

template <typename Tuple, typename Func>
void for_each(Tuple&& tuple, Func&& func) {
  constexpr std::size_t size = std::tuple_size<std::decay_t<Tuple>>::value;
  for_each_impl(
      std::forward<Tuple>(tuple), std::forward<Func>(func),
      std::make_index_sequence<size>{});
}

template <typename Tuple, typename Func, std::size_t... Is>
void for_each_impl_idxed(
    Tuple&& tuple, Func&& func, std::index_sequence<Is...>) {
  (func(std::get<Is>(tuple), Is), ...);  // Fold expression (C++17)
}

template <typename Tuple, typename Func>
void for_each_idxed(Tuple&& tuple, Func&& func) {
  constexpr std::size_t size = std::tuple_size<std::decay_t<Tuple>>::value;
  for_each_impl_idxed(
      std::forward<Tuple>(tuple), std::forward<Func>(func),
      std::make_index_sequence<size>{});
}

}  // namespace vutils
}  // namespace vulpes

#endif  // VULPES_UTILS_VVUTILS_HPP_
