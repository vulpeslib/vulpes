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
    m_integrals.resize(n_dof_loc, n_dof_loc);
    m_face_integrals.resize(n_dof_loc, n_dof_loc);
    m_update_flags = m_fe_expression.computeUpdateFlags();
  }

  void integrate(MeshType::index_t cell_id) { self().integrate(cell_id); };

  const auto &getIntegrals() const { return m_integrals; }
  const auto &getFaceIntegrals() const { return m_face_integrals; }
  const auto &getFaceIntegralsNeigh() const { return m_face_integrals_neigh; }

 protected:
  auto &self() { return static_cast<WeakFormIntegrator const &>(*this); }
  const auto &self() const { return static_cast<WeakFormIntegrator &>(*this); }
  const MeshType &m_mesh;
  const dofs::DofHandler<MeshType> &m_dof_handler;
  const fe::FeExpressionBase<MeshType::self_dim, FeExpression> &m_fe_expression;

  fe::UpdateFlagsType m_update_flags;
  Eigen::MatrixXd m_integrals;
  Eigen::MatrixXd m_face_integrals;
  Eigen::Tensor<double, 3> m_face_integrals_neigh;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
