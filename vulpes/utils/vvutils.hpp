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

#ifndef VULPES_UTILS_VVUTILS_HPP_
#define VULPES_UTILS_VVUTILS_HPP_

#include <algorithm>
#include <iterator>
#include <ostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace vulpes {

namespace vvutils {
namespace internal {
// Trait: true for std::vector, std::set, and std::array; enables the
// generic operator<< below for these container types.
template <typename T>
struct is_printable_container : std::false_type {};

template <typename... Args>
struct is_printable_container<std::vector<Args...>> : std::true_type {};

template <typename... Args>
struct is_printable_container<std::set<Args...>> : std::true_type {};

template <typename T, std::size_t N>
struct is_printable_container<std::array<T, N>> : std::true_type {};
}  // namespace internal
}  // namespace vvutils

/**
 * @brief Print a container's elements to a stream, separated and wrapped by
 *        the given strings.
 * @tparam Container Any type exposing begin()/end() over streamable
 *         elements.
 * @param os Output stream to write to.
 * @param container The container whose elements are printed.
 * @param separator String inserted between consecutive elements.
 * @param postpend String appended after the last element.
 * @param prepend String written before the first element.
 * @return `os`, for chaining.
 */
template <typename Container>
std::ostream& print(
    std::ostream& os,
    const Container& container,
    const std::string& separator = ",",
    const std::string& postpend = "\n",
    const std::string& prepend = "") {
  auto it = container.begin();
  if (!prepend.empty()) {
    os << prepend;
  }
  if (it != container.end()) {
    os << *it;
    ++it;
    for (; it != container.end(); ++it) {
      os << separator << *it;
    }
  }
  if (!postpend.empty()) {
    os << postpend;
  }
  return os;
}

/**
 * @brief Stream a std::vector, std::set, or std::array via print().
 * @tparam Container A std::vector, std::set, or std::array.
 * @param os Output stream to write to.
 * @param container The container to print.
 * @return `os`, for chaining.
 */
template <typename Container>
typename std::enable_if<
    vvutils::internal::is_printable_container<Container>::value,
    std::ostream&>::type
operator<<(std::ostream& os, const Container& container) {
  return print(os, container);
}

namespace vutils {
/**
 * @brief Build a new vector by selecting elements of `source` at the given
 *        indices.
 * @tparam T Element type.
 * @tparam IndexType Integral index type.
 * @param source The vector to select elements from.
 * @param indices Indices into `source`, in the desired output order.
 * @return A new vector containing `source[indices[0]], source[indices[1]],
 *         ...`.
 */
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

// Implementation helper for for_each(): applies func to every tuple
// element.
template <typename Tuple, typename Func, std::size_t... Is>
void for_each_impl(Tuple&& tuple, Func&& func, std::index_sequence<Is...>) {
  (func(std::get<Is>(tuple)), ...);  // Fold expression (C++17)
}

/**
 * @brief Apply `func` to every element of `tuple`, in order.
 * @tparam Tuple Any std::tuple-like type.
 * @tparam Func Callable invocable with each element of `tuple`.
 * @param tuple The tuple to iterate over.
 * @param func The callable applied to each element.
 */
template <typename Tuple, typename Func>
void for_each(Tuple&& tuple, Func&& func) {
  for_each_impl(
      std::forward<Tuple>(tuple), std::forward<Func>(func),
      std::make_index_sequence<std::tuple_size<std::decay_t<Tuple>>::value>{});
}

// Implementation helper for for_each_idxed(): applies func to every tuple
// element together with its index.
template <typename Tuple, typename Func, std::size_t... Is>
void for_each_impl_idxed(
    Tuple&& tuple, Func&& func, std::index_sequence<Is...>) {
  (func(std::get<Is>(tuple), Is), ...);  // Fold expression (C++17)
}

/**
 * @brief Apply `func` to every element of `tuple` together with its index.
 * @tparam Tuple Any std::tuple-like type.
 * @tparam Func Callable invocable with each element of `tuple` and its
 *         std::size_t index.
 * @param tuple The tuple to iterate over.
 * @param func The callable applied to each (element, index) pair.
 */
template <typename Tuple, typename Func>
void for_each_idxed(Tuple&& tuple, Func&& func) {
  for_each_impl_idxed(
      std::forward<Tuple>(tuple), std::forward<Func>(func),
      std::make_index_sequence<std::tuple_size<std::decay_t<Tuple>>::value>{});
}

}  // namespace vutils
}  // namespace vulpes

#endif  // VULPES_UTILS_VVUTILS_HPP_
