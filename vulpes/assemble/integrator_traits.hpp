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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_TRAITS_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_TRAITS_HPP_

#include <tuple>
#include <type_traits>

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace assemble {

namespace internal {

//////////////////////////////////////////////////////////////////////////////
// check if type is a tuple
//////////////////////////////////////////////////////////////////////////////

// Primary template: Default case, assumes T is NOT a tuple
template <typename T>
struct is_tuple : std::false_type {};

// Specialization: If T is a std::tuple with any types, it is a tuple
template <typename... Args>
struct is_tuple<std::tuple<Args...>> : std::true_type {};

template <typename T>
inline constexpr bool is_tuple_v = is_tuple<T>::value;

//////////////////////////////////////////////////////////////////////////////
// check if type is fe::FeExpressionBase derived
//////////////////////////////////////////////////////////////////////////////

// Type trait to check if a type is derived from FeExpressionBase
template <typename T, typename = void>
struct is_fe_expression_derived : std::false_type {};

// Helper to check any dimension
template <typename T, size_t Dim>
struct is_fe_expression_derived_dim
    : std::bool_constant<
          std::is_convertible_v<T*, fe::FeExpressionBase<Dim, T>*>> {};

// Specialization that checks if T derives from FeExpressionBase of any
// supported dimension
template <typename T>
struct is_fe_expression_derived<T, std::void_t<>>
    : std::bool_constant<
          is_fe_expression_derived_dim<T, 1>::value ||
          is_fe_expression_derived_dim<T, 2>::value ||
          is_fe_expression_derived_dim<T, 3>::value> {};

// Helper variable template
template <typename T>
inline constexpr bool is_fe_expression_derived_v =
    is_fe_expression_derived<T>::value;

//////////////////////////////////////////////////////////////////////////////
// check if type is a tuple of fe::FeExpressionBase pointers
//////////////////////////////////////////////////////////////////////////////

// Check if all types inside a tuple are trivially copyable
template <typename T, typename = void>
struct is_tuple_of_fe_expr_pointers : std::false_type {
};  // Default case: false

// Specialization for std::tuple
template <typename... Args>
struct is_tuple_of_fe_expr_pointers<
    std::tuple<Args...>,
    std::enable_if_t<
        (std::conjunction_v<std::is_pointer<Args>...>) &&
        (std::conjunction_v<
            is_fe_expression_derived<std::remove_pointer_t<Args>>...>)>>
    : std::true_type {};

template <typename T>
inline constexpr bool is_tuple_of_fe_expr_pointers_v =
    is_tuple_of_fe_expr_pointers<T>::value;

//////////////////////////////////////////////////////////////////////////////
// split a tuple in fe::Expression that are linear-bilinear
//////////////////////////////////////////////////////////////////////////////

// Helper: if the I-th element’s type has is_bilinear==true, wrap it in a tuple;
// otherwise, return an empty tuple.
template <typename Tuple, std::size_t I>
constexpr auto extract_true(Tuple&& t) {
  if constexpr (
      std::remove_pointer_t<
          std::tuple_element_t<I, std::decay_t<Tuple>>>::is_bilinear ==
      fe::IsBilinear) {
    return std::make_tuple(std::get<I>(std::forward<Tuple>(t)));
  } else {
    return std::tuple<>{};
  }
}

// Similarly, for false:
template <typename Tuple, std::size_t I>
constexpr auto extract_false(Tuple&& t) {
  if constexpr (!(std::remove_pointer_t<std::tuple_element_t<
                      I, std::decay_t<Tuple>>>::is_bilinear ==
                  fe::IsBilinear)) {
    return std::make_tuple(std::get<I>(std::forward<Tuple>(t)));
  } else {
    return std::tuple<>{};
  }
}

// Main implementation: iterate over all indices of the tuple.
template <typename Tuple, std::size_t... Is>
constexpr auto split_tuple_impl(Tuple&& t, std::index_sequence<Is...>) {
  auto true_tuple = std::tuple_cat(extract_true<Tuple, Is>(t)...);
  auto false_tuple = std::tuple_cat(extract_false<Tuple, Is>(t)...);
  return std::make_pair(true_tuple, false_tuple);
}

// Convenience wrapper that deduces the tuple size.
template <typename... Ts>
constexpr auto split_expression_tuple(std::tuple<Ts...> t) {
  return split_tuple_impl(t, std::index_sequence_for<Ts...>{});
}
}  // namespace internal

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_TRAITS_HPP_
