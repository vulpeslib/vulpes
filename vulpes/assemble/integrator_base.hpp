// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_polys.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace assemble {

template <typename MeshType, typename FeExpression, typename WeakFormIntegrator>
class WeakFormIntegratorBase {
 public:
  WeakFormIntegratorBase(
      const MeshType &mesh, const dofs::DofHandler<MeshType> &dof_handler,
      const fe::FeExpressionBase<MeshType::self_dim, FeExpression>
          &fe_expression)
      : m_mesh(mesh),
        m_dof_handler(dof_handler),
        m_fe_expression(fe_expression) {
    const auto n_dof_loc = this->m_fe_expression.feSpace().getBasis().size();
    this->m_integrals.resize(n_dof_loc, n_dof_loc);
  }

  void integrate(MeshType::index_t cell_id) { self().integrate(cell_id); };

  const auto &getIntegrals() const { return m_integrals; }

 protected:
  auto &self() { return static_cast<WeakFormIntegrator const &>(*this); }
  const auto &self() const { return static_cast<WeakFormIntegrator &>(*this); }
  const MeshType &m_mesh;
  const dofs::DofHandler<MeshType> &m_dof_handler;
  const fe::FeExpressionBase<MeshType::self_dim, FeExpression> &m_fe_expression;

  Eigen::MatrixXd m_integrals;
};

//  template <typename FeExpression>
//   void integrateSimplexify(
//       MeshType::index_t cell_id,
//       const fe::FeExpressionBase<MeshType::self_dim, FeExpression>
//           &expression) {

//   };
//   template <typename FeExpression>
//   void integrateQFreeMonomial(
//       MeshType::index_t cell_id,
//       const fe::FeExpressionBase<MeshType::self_dim, FeExpression>
//           &expression) {
//     fe_poly.reinit(cell, expression);
//     //   expression.evaluatePoly();
//     //   expression.str();  // cache it in hash-map
//     //   for (const unsigned int i : fe_values.dof_indices()) {
//     //     for (const unsigned int j : fe_values.dof_indices()) {
//     //       for (const auto &monomial : fe_poly.polynomial(i, j)) {
//     //         const auto &k = monomial.index();
//     //         cell_matrix(i, j) += fe_poly.getMonomialIntegral(k) *
//     //         monomial.coef();
//     //       }
//     //     }
//     //   }
//   };
//   template <typename FeExpression>
//   void integrateSukumar(MeshType::index_t cell_id,
//                         const fe::FeExpressionBase<MeshType::self_dim,
//                                                    FeExpression> &expression)
//                                                    {
//   };

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
