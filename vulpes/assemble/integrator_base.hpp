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

#include <algorithm>
#include <iostream>
#include <tuple>
#include <unordered_map>

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_traits.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/profiler.hpp"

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
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face)
      : m_mesh(mesh),
        m_cell_manager(cell_manager),
        m_fe_expression(fe_expression),
        m_fe_expression_face(fe_expression_face),
        m_fe_space(std::get<0>(fe_expression)->feSpace()) {
    const uint32_t n_dof_loc = m_fe_space.getBasis().size();
    m_integrals.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_expr_bilinear);
    m_rhs.resize(n_dof_loc * nblocks, s_n_expr_linear);
    m_face_integrals.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_face_expr_bilinear);
    m_face_rhs.resize(n_dof_loc * nblocks, s_n_face_expr_linear);
    using index_t = typename MeshType::index_t;
    index_t n_max_neigh = 0;
    for (index_t cid = 0; cid < mesh.getDualMap().size(); ++cid) {
      n_max_neigh = std::max(n_max_neigh, mesh.getDualMap()[cid].size());
    }
    m_face_integrals_neigh.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_face_expr, n_max_neigh);
    computeMaxOrder();
    computeUpdateFlags();
    buildWeakFormPointerTable();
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

  const CellType& getCell(index_t cell_id, bool update_mapping = false) {
    const auto& cell = m_cell_manager.getCell(cell_id);
    if (update_mapping) {
      m_mapping = m_cell_manager.getMapping(cell_id).get();
    }
    return cell;
  }

  void preallocate(index_t cell_id) {
    m_integrals.setZero();
    m_rhs.setZero();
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
    m_face_integrals_neigh.setZero();
  }

  void findCellNeigh() {
    m_fe_values.setFaceId(m_face_id);
    if (m_need_neigh_cell) {
      m_cell_neigh_info = m_cell_manager.findCellNeigh(m_cell_id, m_face_id);
      if (m_cell_neigh_info.have_neigh) {
        auto& neigh_fe_values = m_fe_values.neighValues();
        neigh_fe_values.setCellId(m_cell_neigh_info.neigh_cell_id);
        neigh_fe_values.setFaceId(m_cell_neigh_info.loc_neigh_face_id);
        getCell(m_cell_neigh_info.neigh_cell_id);
      }
    } else {
      m_cell_neigh_info = decltype(m_cell_neigh_info){};
    }
    m_fe_values.setHasFaceNeigh(m_cell_neigh_info.have_neigh);
  }

  void applyBasisScaling() {
    if constexpr (FeType::needBasisScaling()) {
      const auto& mapping = m_cell_manager.getMapping(m_cell_id);
      const double scaling2 = mapping->jacobianDet({});
      const double scaling = std::sqrt(scaling2);

      m_rhs /= scaling;
      Eigen::Map<Eigen::Vector<double, -1>> integrals_map(
          m_integrals.data(), m_integrals.size());
      integrals_map /= scaling2;

      m_face_rhs /= scaling;
      Eigen::Map<Eigen::Vector<double, -1>> face_integrals_map(
          m_face_integrals.data(), m_face_integrals.size());
      face_integrals_map /= scaling2;

      const auto n_neigh = m_mesh.getDualMap()[m_cell_id].size();
      for (index_t ni = 0; ni < n_neigh; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[m_cell_id][ni];
        const auto& neigh_map = m_cell_manager.getMapping(neigh_cell_id);
        const double neigh_scaling = std::sqrt(neigh_map->jacobianDet({}));
        Eigen::Map<Eigen::Vector<double, -1>> face_integrals_neigh_map(
            &m_face_integrals_neigh(0, 0, 0, ni), m_face_integrals.size());
        face_integrals_neigh_map /= (scaling * neigh_scaling);
      }
    }
  }

  Eigen::Map<Eigen::MatrixXd> getCurrFaceIntegral(
      const auto& expr, Eigen::Index expr_id) {
    const bool expr_need_neigh =
        expr->computeUpdateFlags() & fe::UpdateNeighborValues;
    if (expr_need_neigh && (!m_cell_neigh_info.have_neigh)) {
      return Eigen::Map<Eigen::MatrixXd>{nullptr, 0, 0};
    }
    // the fe expression might want to skip a face
    // e.g. for Dirichlet boundary conditions
    if (!expr->precompute(m_fe_values, m_cell_manager.getCells())) {
      return Eigen::Map<Eigen::MatrixXd>{nullptr, 0, 0};
    }
    double* data_ptr =
        expr_need_neigh
            ? &m_face_integrals_neigh(
                  0, 0, expr_id, m_cell_neigh_info.loc_neigh_cell_id)
            : &m_face_integrals(0, 0, expr_id);
    const Eigen::Index n_dof_loc = m_fe_space.getBasis().size();
    return Eigen::Map<Eigen::MatrixXd>{
        data_ptr, n_dof_loc * nblocks, n_dof_loc * nblocks};
  }

  void buildWeakFormPointerTable() {
    const auto check = [](auto it_inserted) {
      const auto [it, inserted] = it_inserted;
      if (!inserted) {
        std::cout << "ERROR: you are using the same weak form twice!"
                  << std::endl;
        std::exit(-1);
      }
    };
    auto [bilinear_fe_expression, non_bilinear_fe_expression] =
        internal::split_expression_tuple(m_fe_expression);
    vutils::for_each_idxed(
        bilinear_fe_expression,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          check(m_wf_ptr_table.emplace(
              static_cast<void*>(expr_ptr), &m_integrals(0, 0, expr_id)));
        });
    vutils::for_each_idxed(
        non_bilinear_fe_expression,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          check(m_wf_ptr_table.emplace(
              static_cast<void*>(expr_ptr), &m_rhs(0, expr_id)));
        });
    auto [bilinear_fe_expression_face, non_bilinear_fe_expression_face] =
        internal::split_expression_tuple(m_fe_expression_face);
    vutils::for_each_idxed(
        bilinear_fe_expression_face,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          const bool expr_need_neigh =
              expr_ptr->computeUpdateFlags() & fe::UpdateNeighborValues;
          if (expr_need_neigh) {
            check(m_wf_ptr_table.emplace(
                static_cast<void*>(expr_ptr),
                &m_face_integrals_neigh(0, 0, expr_id, 0)));
          } else {
            check(m_wf_ptr_table.emplace(
                static_cast<void*>(expr_ptr),
                &m_face_integrals(0, 0, expr_id)));
          }
        });
    vutils::for_each_idxed(
        non_bilinear_fe_expression_face,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          check(m_wf_ptr_table.emplace(
              static_cast<void*>(expr_ptr), &m_face_rhs(0, expr_id)));
        });
  }

  const auto& getIntegrals() const { return m_integrals; }
  const auto& getRhsIntegrals() const { return m_rhs; }
  const auto& getFaceIntegrals() const { return m_face_integrals; }
  const auto& getRhsFaceIntegrals() const { return m_face_rhs; }
  const auto& getFaceIntegralsNeigh() const { return m_face_integrals_neigh; }

  const auto getIntegral(auto wf_ptr, index_t loc_neigh_id = 0) const {
    assert(
        (wf_ptr->computeUpdateFlags() & fe::UpdateNeighborValues) ||
        (loc_neigh_id == 0));
    constexpr bool is_bilinear =
        std::remove_pointer_t<decltype(wf_ptr)>::is_bilinear == fe::IsBilinear;
    const Eigen::Index n_dof_loc = m_fe_space.getBasis().size();
    const auto nrows = n_dof_loc * nblocks;
    const auto ncols = is_bilinear ? nrows : 1;
    const auto slice_neigh_size = nrows * ncols * s_n_face_expr;
    const double* data = m_wf_ptr_table.at(wf_ptr);
    return Eigen::Map<const Eigen::MatrixXd>{
        data + loc_neigh_id * slice_neigh_size, nrows, ncols};
  }

 protected:
  const MeshType& m_mesh;
  CellManager<MeshType, FeType>& m_cell_manager;
  FeExpressionTuple m_fe_expression;
  FeExpressionFaceTuple m_fe_expression_face;
  const FeType& m_fe_space;
  std::size_t m_order = -1;
  std::size_t m_order_face = -1;
  std::unordered_map<void*, double*> m_wf_ptr_table;

  fe::UpdateFlagsType m_update_flags = 0;
  fe::UpdateFlagsType m_update_flags_face = 0;
  Eigen::Tensor<double, 3> m_integrals;
  Eigen::MatrixXd m_rhs;
  Eigen::Tensor<double, 3> m_face_integrals;
  Eigen::MatrixXd m_face_rhs;
  Eigen::Tensor<double, 4> m_face_integrals_neigh;

  fe::FeValues<dim> m_fe_values;

  bool m_need_neigh_cell = -1;
  // subset of the above, if this true, than the above is true
  bool m_need_neigh_values = -1;

  using CellNeighInfo = CellManager<MeshType, FeType>::NeighInfo;
  index_t m_cell_id = -1;
  index_t m_face_id = -1;
  CellNeighInfo m_cell_neigh_info;
  const MappingType* m_mapping = nullptr;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
