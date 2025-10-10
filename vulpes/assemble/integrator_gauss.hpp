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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_GAUSS_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_GAUSS_HPP_

#include <memory>
#include <tuple>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace assemble {

/**
 * @brief Class to perform numerical integration of weak form integrals using
 * Gaussian quadrature rules, thus is only for cells with standard shapes (e.g.
 * simplices, tensors).
 *
 * @warning This class is completely WORK IN PROGRESS and should not be used.
 */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorGauss : public WeakFormIntegratorBase<
                                    MeshType,
                                    FeExpressionTuple,
                                    FeExpressionFaceTuple> {
 public:
  using index_t = typename MeshType::index_t;
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;
  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  static inline constexpr std::size_t dim = MeshType::self_dim;
  static inline constexpr uint32_t s_n_expr =
      WeakFormIntegratorBaseType::s_n_expr;
  static inline constexpr uint32_t s_n_face_expr =
      WeakFormIntegratorBaseType::s_n_face_expr;

  WeakFormIntegratorGauss(
      const MeshType& mesh,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(mesh, fe_expression, fe_expression_face) {
    // cache quadrature rule depending on element type
    constexpr auto elem_type = FeType::elemType();
    // static_assert(
    //     (elem_type == fe::FeType::Simplex) ||
    //     (elem_type == fe::FeType::Tensor));
    // switch (elem_type) {
    //   case fe::FeType::Simplex: {
    //     const auto order = std::max(fe_expression.computeOrder(), 1UL);
    //     m_qrule_mpf = *qrule::QuadratureLibrary<dim, mpf_class>::getRule(
    //         qrule::QuadratureElemType::Simplex, order);
    //     break;
    //   }
    //   case fe::FeType::Tensor: {
    //     const auto order =
    //         std::max((fe_expression.computeOrder() + 1) / 2, 1UL);
    //     m_qrule_mpf = *qrule::QuadratureLibrary<dim, mpf_class>::getRule(
    //         qrule::QuadratureElemType::TensorLegendre, order);
    //     break;
    //   }
    // }
    // some fe spaces are not defined on the qrule reference element,
    // i.e. [0, 1]^n. E.g., modal tensor legendre are defined in [-1, 1]^n
    // TODO: implement the fespace methods
    // if constexpr
    // (fe_expression.feSpace().referenceElementNeedTrasformation()) {
    //   const auto mapping = fe_expression.feSpace().getQruleMapping();
    //   for (auto& pt : m_qrule_mpf.nodes) {
    //     pt.weight *= mapping.jacobianDet({});
    //     mapping.transform_(
    //         Eigen::Map<geometry::Point<mpf_class, dim>>(pt.point.data()));
    //   }
    // }
    m_qrule_d = qrule::castRule<double>(m_qrule_mpf);
    const auto& fe_space = std::get<0>(this->m_fe_expression)->feSpace();
    m_fe_values.evalOnReferenceFrame(fe_space.getBasisFast(), m_qrule_d);
  }

  void integrate(MeshType::index_t cell_id) {
    // TODO: assert cell is compatible with fe space
    const Eigen::Index n_q_nodes = m_qrule_d.nodes.size();
    const auto& fe_space = std::get<0>(this->m_fe_expression)->feSpace();
    const Eigen::Index n_dof_loc = fe_space.getBasis().size();
    // TODO: cache cell
    constexpr auto cell_options = FeType::cellInitOptions();
    this->m_cells[cell_id] =
        std::make_unique<geometry::Cell<dim, double, index_t>>(
            this->m_mesh, cell_id, cell_options);
    const auto& cell = *this->m_cells[cell_id];
    const auto mapping = fe_space.getMapping(cell);
    m_fe_values.evalAndApplyMapping(
        mapping, this->m_update_flags | fe::UpdateWeights);
    this->m_integrals.setZero();
    for (Eigen::Index q = 0; q < n_q_nodes; ++q) {
      for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
        // TODO: it is worth it to make further local copies
        // of data used in the expression to increase cache locality
        // this should have ~10% speed-up
        for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
          uint32_t expr_id = 0;
          // TODO: evaluate if the std::apply is better as the most inner
          // loop (like now) or in the most outer loop
          std::apply(
              [this, &expr_id, i, j, q](auto&&... exprs) {
                ((this->m_integrals(i, j, expr_id++) +=
                  exprs->evaluate(m_fe_values, i, j, q) *
                  m_fe_values.weights()[q]),
                 ...);
              },
              this->m_fe_expression);
        }
      }
    }
  }

 protected:
  fe::FeValues<dim> m_fe_values;

  qrule::QuadratureRule<mpf_class, dim> m_qrule_mpf;
  qrule::QuadratureRule<double, dim> m_qrule_d;
  qrule::QuadratureRule<mpf_class, dim - 1> m_qrule_face_mpf;
  qrule::QuadratureRule<double, dim - 1> m_qrule_face_d;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_GAUSS_HPP_
