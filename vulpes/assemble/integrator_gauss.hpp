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

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace assemble {

template <typename MeshType, typename FeExpression>
class WeakFormIntegratorGauss
    : WeakFormIntegratorBase<
          MeshType,
          FeExpression,
          WeakFormIntegratorGauss<MeshType, FeExpression>> {
 public:
  static inline constexpr std::size_t dim = MeshType::self_dim;

  WeakFormIntegratorGauss(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const fe::FeExpressionBase<dim, FeExpression>& fe_expression)
      : WeakFormIntegratorBase<
            MeshType,
            FeExpression,
            WeakFormIntegratorGauss<MeshType, FeExpression>>(
            mesh, dof_handler, fe_expression) {
    // // cache quadrature rule depending on element type
    // using FeSpace = std::decay_t<decltype(fe_expression.feSpace())>;
    // const auto elem_type = FeSpace::elemType();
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
    //   default:
    //     assert(
    //         false &&
    //         "This FE is neither Simplex nor Tensor, cannot use Gaussian "
    //         "integration");
    //     break;
    // }
    // // some fe spaces are not defined of the qrule reference element
    // // e.g. modal tensor legendre are defined in [-1, 1]^n
    // if (fe_expression.feSpace().needTrasformation()) {
    //   const auto mapping = fe_expression.feSpace().getMapping();
    //   for (auto& pt : m_qrule_mpf.nodes) {
    //     pt.weight *= mapping.jacobianDet({});
    //     mapping.transform_(
    //         Eigen::Map<geometry::Point<mpf_class, dim>>(pt.point.data()));
    //   }
    // }
    // m_qrule_d = qrule::castRule<double>(m_qrule_mpf);
  }

  void integrate(MeshType::index_t cell_id) {
    // // TODO: assert cell is compatible with fe space
    // const auto n_q_nodes = m_qrule_d->nodes.size();
    // const auto n_dof_loc = this->m_fe_expression.feSpace().getBasis().size();
    // // TODO: cache cell
    // const auto cell =
    //     geometry::Cell<dim, double, std::size_t>{this->m_mesh, cell_id};
    // m_fe_values.evalAndApplyMapping(
    //     cell, this->m_fe_expression.computeUpdateFlags());
    // m_integrals.setZero();
    // for (std::size_t q = 0; q < n_q_nodes; ++q) {
    //   for (std::size_t i = 0; i < n_dof_loc; ++i) {
    //     for (std::size_t j = 0; j < n_dof_loc; ++j) {
    //       m_integrals(i, j) +=
    //           this->m_fe_expression.evaluate(m_fe_values, i, j, q) *
    //           m_fe_values.weights()[q];
    //     }
    //   }
    // }
  }

 protected:
  fe::FeValues<dim> m_fe_values;

  Eigen::MatrixXd m_integrals;
  qrule::QuadratureRule<mpf_class, dim> m_qrule_mpf;
  qrule::QuadratureRule<double, dim> m_qrule_d;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_GAUSS_HPP_
