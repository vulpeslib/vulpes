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

#include "vulpes/assemble/integrator_traits.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace assemble {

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
  /// total number of expression integrated inside the cell
  static inline constexpr index_t s_n_expr =
      std::tuple_size<FeExpressionTuple>{};
  /// total number of expression integrated on the boundary of the cell
  static inline constexpr index_t s_n_face_expr =
      std::tuple_size<FeExpressionFaceTuple>{};

  using FeExpressionTupleBilinear =
      decltype(internal::split_expression_tuple(FeExpressionTuple{}).first);
  using FeExpressionTupleLinear =
      decltype(internal::split_expression_tuple(FeExpressionTuple{}).second);
  /// total number of bilinear expression integrated inside the cell
  static inline constexpr index_t s_n_expr_bilinear =
      std::tuple_size<FeExpressionTupleBilinear>{};
  /// total number of linear expression integrated inside the cell
  static inline constexpr index_t s_n_expr_linear =
      std::tuple_size<FeExpressionTupleLinear>{};

  using FeExpressionTupleFaceBilinear =
      decltype(internal::split_expression_tuple(FeExpressionFaceTuple{}).first);
  using FeExpressionTupleFaceLinear =
      decltype(internal::split_expression_tuple(FeExpressionFaceTuple{})
                   .second);
  /// total number of bilinear expression integrated on the boundary of the cell
  static inline constexpr index_t s_n_face_expr_bilinear =
      std::tuple_size<FeExpressionTupleFaceBilinear>{};
  /// total number of linear expression integrated on the boundary of the cell
  static inline constexpr index_t s_n_face_expr_linear =
      std::tuple_size<FeExpressionTupleFaceLinear>{};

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
    const uint32_t n_dof_loc = m_fe_space.getBasis().size();
    m_integrals.resize(n_dof_loc, n_dof_loc, s_n_expr);
    m_rhs.resize(n_dof_loc, s_n_expr);
    m_face_integrals.resize(n_dof_loc, n_dof_loc, s_n_face_expr);
    m_face_rhs.resize(n_dof_loc, s_n_face_expr);
    computeMaxOrder();
    computeUpdateFlags();
    m_cells.resize(m_mesh.numCells());
    m_cell_is_normalized.resize(m_mesh.numCells(), false);

    std::cout << s_n_expr_bilinear << std::endl;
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
  const auto& getRhsIntegrals() const { return m_rhs; }
  const auto& getFaceIntegrals() const { return m_face_integrals; }
  const auto& getRhsFaceIntegrals() const { return m_face_rhs; }
  const auto& getFaceIntegralsNeigh() const { return m_face_integrals_neigh; }
  const auto& getCells() const { return m_cells; }

 protected:
  const MeshType& m_mesh;
  const dofs::DofHandler<MeshType>& m_dof_handler;
  FeExpressionTuple m_fe_expression;
  FeExpressionFaceTuple m_fe_expression_face;
  const FeType& m_fe_space;
  std::size_t m_order = -1;
  std::size_t m_order_face = -1;

  fe::UpdateFlagsType m_update_flags = 0;
  fe::UpdateFlagsType m_update_flags_face = 0;
  Eigen::Tensor<double, 3> m_integrals;
  Eigen::MatrixXd m_rhs;
  Eigen::Tensor<double, 3> m_face_integrals;
  Eigen::MatrixXd m_face_rhs;
  Eigen::Tensor<double, 4> m_face_integrals_neigh;

  // cell
  using CellType = geometry::Cell<MeshType::self_dim, double, index_t>;
  std::vector<std::unique_ptr<CellType>> m_cells;
  std::vector<bool> m_cell_is_normalized;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
