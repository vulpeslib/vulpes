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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_

namespace vulpes {
namespace assemble {

template <typename MeshType>
class WeakFormIntegratorSimplexify
    : WeakFormIntegratorBase<MeshType, WeakFormIntegratorSimplexify<MeshType>> {
 public:
  WeakFormIntegratorSimplexify(const MeshType &mesh,
                               const dofs::DofHandler<MeshType> &dof_handler)
      : WeakFormIntegratorBase<MeshType,
                               WeakFormIntegratorSimplexify<MeshType>>(
            mesh, dof_handler) {}

  template <typename FeExpression>
  void integrate(MeshType::index_t cell_id,
                 const fe::FeExpressionBase<MeshType::self_dim, FeExpression>
                     &expression) {
    // get q rule
    // m_fe_values.reinit(cell, expression);
    //   cell_matrix = 0;
    //   for (const unsigned int q_index : fe_values.quadrature_point_indices())
    //   {
    //     for (const unsigned int i : fe_values.dof_indices()) {
    //       for (const unsigned int j : fe_values.dof_indices()) {
    //         cell_matrix(i, j) += expression.evaluate(i, j, q_index) * dx;
    //       }
    //     }
    //   }
  }

 protected:
  fe::FeValues<MeshType::self_dim> m_fe_values;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
