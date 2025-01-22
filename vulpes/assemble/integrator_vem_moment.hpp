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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_VEM_MOMENT_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_VEM_MOMENT_HPP_

#include <tuple>

#include "vulpes/assemble/integrator_base.hpp"

namespace vulpes {
namespace assemble {

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorVemMoment : public WeakFormIntegratorBase<
                                        MeshType,
                                        FeExpressionTuple,
                                        FeExpressionFaceTuple> {
 public:
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;
  static inline constexpr std::size_t dim = MeshType::self_dim;

  WeakFormIntegratorVemMoment(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, dof_handler, fe_expression, fe_expression_face) {
    const std::size_t order = fe_expression.computeOrder() + 1;

    const auto n_dof_loc = fe_expression.feSpace().getBasis().size();
    m_poly_table.resize(n_dof_loc, n_dof_loc);

    for (std::size_t i = 0; i < n_dof_loc; ++i) {
      const auto poly = fe_expression.evaluatePoly(m_fe_values, i, -1);
      for (std::size_t j = 0; j < n_dof_loc; ++j) {
        // poly is made by many monomials, however, fixed j (and the basis func
        // phi_j) only one of the monomial might be non-zero

        // find the dof corresponding to j
        m_poly_table(i, j) = findCoefDof(poly, j);
      }
    }
  }

  virtual void integrate(MeshType::index_t cell_id) override {
    m_integrals = abs(E) * m_poly_table /
                  fe_expression.evaluatePolyCoef(Mapping{1 / diam});
  }
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_VEM_MOMENT_HPP_
