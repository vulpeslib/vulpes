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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {
namespace assemble {

/*
template <typename MeshType, typename FeExpression>
class WeakFormIntegratorQFree
    : public WeakFormIntegratorBase<
          MeshType,
          FeExpression,
          WeakFormIntegratorQFree<MeshType, FeExpression>> {
 public:
  static inline constexpr std::size_t dim = MeshType::self_dim;

  using FeType = FeExpression::FeSpaceType;
  using PolyType = FeType::FeSpaceType::PolynomialFast;

  WeakFormIntegratorQFree(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const fe::FeExpressionBase<dim, FeExpression>& fe_expression)
      : WeakFormIntegratorBase<
            MeshType,
            FeExpression,
            WeakFormIntegratorQFree<MeshType, FeExpression>>(
            mesh, dof_handler, fe_expression) {
    m_order = fe_expression.computeOrder() + 1;
    const auto n_dof_loc = fe_expression.feSpace().getBasis().size();
    m_poly_table.resize(
        n_dof_loc, (int64_t)n_dof_loc,
        (int64_t)fe_expression.nPolyComponents());

    for (std::size_t i = 0; i < n_dof_loc; ++i) {
      for (std::size_t j = 0; j < n_dof_loc; ++j) {
        const auto poly = fe_expression.evaluatePoly(m_fe_values, i, j);
        for (int64_t k = 0; k < poly.size(); ++k) {
          m_poly_table(i, j, k) = poly[k].template to<double>();
        }
      }
    }
  }

  void integrate(MeshType::index_t cell_id) {
    this->m_integrals.setZero();
    const auto n_dof_loc = this->m_fe_expression.feSpace().getBasis().size();

    // TODO: cache cell
    auto cell = geometry::Cell2D<double>{this->m_mesh, cell_id};
    const geometry::CartesianMapping<double, dim> mapping(cell.bbox());

    // map cell to [-1, 1]^n
    for (int64_t i = 0; i < cell.vtxs().cols(); ++i) {
      mapping.transformInv_({&cell.vtxs()(0, i), dim});
    }
    const double jacDet = mapping.jacobianDet({});

    // TODO: change integration P/Q depending of polynomial type
    const auto [aints, eints] =
        qfree::integrateMonomialsQuadratureFree2D<true>(cell, m_order);
    const datastructure::SimplexDataView<dim, true, double, std::size_t>
        aints_view(aints.begin(), aints.dim());

    // compute transformation coeficients
    // (e.g. the one for the grad-grad term will be different from the mass
    // ones)
    const auto coef = this->m_fe_expression.evaluatePolyCoef(mapping);
    for (std::size_t i = 0; i < n_dof_loc; ++i) {
      for (std::size_t j = 0; j < n_dof_loc; ++j) {
        for (int64_t k = 0; k < coef.size(); ++k) {
          this->m_integrals(i, j) +=
              jacDet * coef[k] * m_poly_table(i, j, k).integrate(aints_view);
        }
      }
    }
  }

 protected:
  std::size_t m_order = -1;
  fe::FeValues<dim> m_fe_values;
  // poly table for the volume expressions
  Eigen::Tensor<PolyType, 4> m_poly_table;
  // poly table for the face expressions
  Eigen::Tensor<PolyType, 4> m_poly_table_face;
  Eigen::Vector<double, -1> m_poly_comps_coef;
};
*/

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
