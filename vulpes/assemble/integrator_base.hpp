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

  static inline constexpr std::size_t dim = MeshType::self_dim;
  using CellType = geometry::Cell<dim, double, index_t>;
  using MappingType = std::decay_t<decltype(FeType::getMapping(CellType{}))>;

  static inline constexpr uint32_t nblocks =
      std::remove_pointer_t<
          std::tuple_element_t<0, FeExpressionTuple>>::k_index_end -
      std::remove_pointer_t<
          std::tuple_element_t<0, FeExpressionTuple>>::k_index_begin;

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
    m_integrals.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_expr_bilinear);
    m_rhs.resize(n_dof_loc, s_n_expr_linear);
    m_face_integrals.resize(n_dof_loc, n_dof_loc, s_n_face_expr_bilinear);
    m_face_rhs.resize(n_dof_loc, s_n_face_expr_linear);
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
          m_fe_expression);
    }
    if constexpr (s_n_face_expr) {
      m_order_face += std::apply(
          [](const auto&... expr) {
            return std::max({expr->computeOrder()...});
          },
          m_fe_expression_face);
    }
  }

  CellType& getCell(index_t cell_id, bool update_mapping = false) {
    Profiler::start("getCell");
    constexpr auto cell_options = FeType::cellInitOptions();

    // create cell
    if (!m_cells[cell_id]) {
      m_cells[cell_id] = std::make_unique<geometry::Cell<dim, double, index_t>>(
          m_mesh, cell_id, cell_options);
    }

    // map cell to reference frame
    auto& cell = *m_cells[cell_id];
    std::unique_ptr<MappingType> mapping;
    if (!m_cell_is_normalized[cell_id]) {
      mapping = std::make_unique<MappingType>(
          m_fe_space.getMapping(*m_cells[cell_id]));
      mapping->transformInv_(cell.vtxs());
      m_cell_is_normalized[cell_id] = true;
    }
    if (update_mapping) {
      if (!mapping) {
        mapping = std::make_unique<MappingType>(
            m_fe_space.getMapping(*m_cells[cell_id]));
      }
      m_mapping = std::move(mapping);
    }
    Profiler::stop("getCell");
    return cell;
  }

  void preallocate(index_t cell_id) {
    m_integrals.setZero();
    m_rhs.setZero();
    const uint32_t n_dof_loc = m_fe_space.getBasis().size();
    m_need_neigh_cell = (m_update_flags_face & fe::UpdateNeighborCell) ||
                        (m_update_flags_face & fe::UpdateNeighborValues);
    m_need_neigh_values = m_update_flags_face & fe::UpdateNeighborValues;
    if (m_need_neigh_cell) {
      m_fe_values.createNeighValues();
    }
    m_cell_id = cell_id;
    m_fe_values.setCellId(m_cell_id);
    if constexpr (s_n_face_expr) {
      m_face_integrals.setZero();
      m_face_rhs.setZero();
    }
    const auto n_neigh = m_mesh.getDualMap()[m_cell_id].size();
    if (m_face_integrals_neigh.dimension(3) < n_neigh) {
      m_face_integrals_neigh.resize(
          n_dof_loc, n_dof_loc, s_n_face_expr, n_neigh);
    }
    m_face_integrals_neigh.setZero();
  }

  void findCellNeigh() {
    m_fe_values.setFaceId(m_face_id);
    m_neigh_cell_id = -1;
    m_loc_neigh_cell_id = -1;
    m_have_neigh = false;
    // find to which neighbor cell this face belongs to
    if (m_need_neigh_cell) {
      // find global face id
      const auto glob_face_id =
          m_mesh.getCellToFacetMap()[m_cell_id][m_face_id];
      // find the two cells to which this face belongs to
      const auto cell_ids = m_mesh.getFacetToCellMap()[glob_face_id];
      // find the cell that is not cell_id
      m_neigh_cell_id = cell_ids[(cell_ids[0] == m_cell_id)];
      m_have_neigh = (m_neigh_cell_id != static_cast<index_t>(-1));
      if (m_have_neigh) {
        // find the local_cell_id in dual map from global id
        const auto& dual_map = m_mesh.getDualMap();
        const auto neighs_begin = dual_map[m_cell_id].begin();
        const auto neighs_end = dual_map[m_cell_id].end();
        m_loc_neigh_cell_id = std::distance(
            neighs_begin, std::find(neighs_begin, neighs_end, m_neigh_cell_id));
        assert(m_loc_neigh_cell_id < dual_map[m_cell_id].size());
        m_fe_values.neighValues().setCellId(m_neigh_cell_id);

        const auto neigh_cell_to_facet =
            m_mesh.getCellToFacetMap()[m_neigh_cell_id];
        const auto loc_neigh_face_id = std::distance(
            neigh_cell_to_facet.begin(),
            std::find(
                neigh_cell_to_facet.begin(), neigh_cell_to_facet.end(),
                glob_face_id));
        assert(loc_neigh_face_id < neigh_cell_to_facet.size());
        m_fe_values.neighValues().setFaceId(loc_neigh_face_id);
        getCell(m_neigh_cell_id);
      }
    }
    m_fe_values.setHasFaceNeigh(m_have_neigh);
  }

  Eigen::Map<Eigen::MatrixXd> getCurrFaceIntegral(
      const auto& expr, Eigen::Index expr_id) {
    const bool expr_need_neigh =
        expr->computeUpdateFlags() & fe::UpdateNeighborValues;
    if (expr_need_neigh && (!m_have_neigh)) {
      return Eigen::Map<Eigen::MatrixXd>{nullptr, 0, 0};
    }
    // the fe expression might want to skip a face
    // e.g. for Dirichlet boundary conditions
    if (!expr->precompute(m_fe_values, m_cells)) {
      return Eigen::Map<Eigen::MatrixXd>{nullptr, 0, 0};
    }
    double* data_ptr = expr_need_neigh ? &m_face_integrals_neigh(
                                             0, 0, expr_id, m_loc_neigh_cell_id)
                                       : &m_face_integrals(0, 0, expr_id);
    const Eigen::Index n_dof_loc = m_fe_space.getBasis().size();
    return Eigen::Map<Eigen::MatrixXd>{data_ptr, n_dof_loc, n_dof_loc};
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

  fe::FeValues<dim> m_fe_values;

  // cell
  std::vector<std::unique_ptr<CellType>> m_cells;
  std::vector<bool> m_cell_is_normalized;

  bool m_need_neigh_cell;
  // subset of the above, if this true, than the above is true
  bool m_need_neigh_values;
  bool m_have_neigh;
  index_t m_cell_id;
  index_t m_face_id;
  index_t m_neigh_cell_id;
  index_t m_loc_neigh_cell_id;
  std::unique_ptr<MappingType> m_mapping;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
