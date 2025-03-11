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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_

#include <tuple>
#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace assemble {

namespace internal {
// Primary template: Default case, assumes T is NOT a tuple
template <typename T>
struct is_tuple : std::false_type {};

// Specialization: If T is a std::tuple with any types, it is a tuple
template <typename... Args>
struct is_tuple<std::tuple<Args...>> : std::true_type {};

template <typename T>
inline constexpr bool is_tuple_v = is_tuple<T>::value;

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

}  // namespace internal

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorBase {
  static_assert(
      internal::is_tuple_of_fe_expr_pointers_v<FeExpressionTuple>,
      "fe_expression must be a tuple of pointer to FeExpression");
  static_assert(
      internal::is_tuple_of_fe_expr_pointers_v<FeExpressionFaceTuple>,
      "fe_expression_face must be a tuple of pointer to FeExpression");

 public:
  using index_t = typename MeshType::index_t;
  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  static inline constexpr uint32_t s_n_expr =
      std::tuple_size<FeExpressionTuple>{};
  static inline constexpr uint32_t s_n_face_expr =
      std::tuple_size<FeExpressionFaceTuple>{};

  WeakFormIntegratorBase(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face)
      : m_mesh(mesh),
        m_dof_handler(dof_handler),
        m_fe_expression(fe_expression),
        m_fe_expression_face(fe_expression_face),
        m_fe_space(std::get<0>(fe_expression)->feSpace()) {
    const uint32_t n_dof_loc =
        std::get<0>(m_fe_expression)->feSpace().getBasis().size();
    m_integrals.resize(n_dof_loc, n_dof_loc, s_n_expr);
    m_face_integrals.resize(n_dof_loc, n_dof_loc, s_n_face_expr);
    computeMaxOrder();
    computeUpdateFlags();
    m_cells.resize(m_mesh.numCells());
    m_cell_is_normalized.resize(m_mesh.numCells(), false);
  }
  virtual ~WeakFormIntegratorBase() = default;

  virtual void integrate(index_t cell_id) = 0;

  void computeUpdateFlags() {
    if constexpr (s_n_expr) {
      m_update_flags |= std::apply(
          [](const auto&... expr) {
            return (expr->computeUpdateFlags() | ...);
          },
          m_fe_expression);
    }
    if constexpr (s_n_face_expr) {
      m_update_flags_face |= std::apply(
          [](const auto&... expr) {
            return (expr->computeUpdateFlags() | ...);
          },
          m_fe_expression_face);
    }
  }

  void computeMaxOrder() {
    m_order = 1;
    m_order_face = 1;
    if constexpr (s_n_expr) {
      m_order += std::apply(
          [](const auto&... expr) {
            return std::max({expr->computeOrder()...});
          },
          this->m_fe_expression);
    }
    if constexpr (s_n_face_expr) {
      m_order_face += std::apply(
          [](const auto&... expr) {
            return std::max({expr->computeOrder()...});
          },
          this->m_fe_expression_face);
    }
  }

  const auto& getIntegrals() const { return m_integrals; }
  const auto& getFaceIntegrals() const { return m_face_integrals; }
  const auto& getFaceIntegralsNeigh() const { return m_face_integrals_neigh; }
  const auto& getCells() const { return m_cells; }

 protected:
  const MeshType& m_mesh;
  const dofs::DofHandler<MeshType>& m_dof_handler;
  FeExpressionTuple m_fe_expression;
  FeExpressionFaceTuple m_fe_expression_face;
  const FeType &m_fe_space;
  std::size_t m_order = -1;
  std::size_t m_order_face = -1;

  fe::UpdateFlagsType m_update_flags = 0;
  fe::UpdateFlagsType m_update_flags_face = 0;
  Eigen::Tensor<double, 3> m_integrals;
  Eigen::Tensor<double, 3> m_face_integrals;
  Eigen::Tensor<double, 4> m_face_integrals_neigh;

  // cell
  using CellType = geometry::Cell<MeshType::self_dim, double, index_t>;
  std::vector<std::unique_ptr<CellType>> m_cells;
  std::vector<bool> m_cell_is_normalized;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
