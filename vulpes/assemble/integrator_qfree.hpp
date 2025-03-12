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

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorQFree : public WeakFormIntegratorBase<
                                    MeshType,
                                    FeExpressionTuple,
                                    FeExpressionFaceTuple> {
 public:
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;
  static inline constexpr std::size_t dim = MeshType::self_dim;
  static inline constexpr uint32_t s_n_expr =
      WeakFormIntegratorBaseType::s_n_expr;
  static inline constexpr uint32_t s_n_face_expr =
      WeakFormIntegratorBaseType::s_n_face_expr;

  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  using PolyType = FeType::FeSpaceType::PolynomialFast;
  using index_t = typename MeshType::index_t;

  WeakFormIntegratorQFree(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, dof_handler, fe_expression, fe_expression_face) {
    // WARNING: we assume all the expression we integrate have the same FeSpace
    const auto& fe_space = std::get<0>(this->m_fe_expression)->feSpace();
    const Eigen::Index n_dof_loc = fe_space.getBasis().size();

    vutils::for_each_idxed(
        fe_expression, [this, n_dof_loc](const auto& expr, std::size_t idx) {
          const Eigen::Index n_comps = expr->nPolyComponents();
          m_poly_table[idx].resize(n_dof_loc, n_dof_loc, n_comps);
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              const auto poly = expr->evaluatePoly(m_fe_values, i, j);
              for (Eigen::Index k = 0; k < poly.size(); ++k) {
                m_poly_table[idx](i, j, k) = poly[k].template to<double>();
              }
            }
          }
        });
  }

  void integrate(index_t cell_id) {
    this->m_integrals.setZero();
    // WARNING: we assume all the expression we integrate have the same FeSpace
    const auto& fe_space = std::get<0>(this->m_fe_expression)->feSpace();
    const Eigen::Index n_dof_loc = fe_space.getBasis().size();

    // TODO: cache cell
    constexpr auto cell_options = FeType::cellInitOptions();
    if (!this->m_cells[cell_id]) {
      this->m_cells[cell_id] =
          std::make_unique<geometry::Cell<dim, double, index_t>>(
              this->m_mesh, cell_id, cell_options);
    }
    auto& cell = *this->m_cells[cell_id];
    const auto mapping = fe_space.getMapping(cell);
    // map cell to reference element
    for (int64_t i = 0; i < cell.vtxs().cols(); ++i) {
      mapping.transformInv_({&cell.vtxs()(0, i), dim});
    }
    const double jac_det = mapping.jacobianDet({});

    // TODO: change integration P/Q depending of polynomial type
    const auto order = static_cast<index_t>(this->m_order);
    const auto [aints, eints] =
        qfree::integrateMonomialsQFree<true, false, dim, double, index_t>(
            cell, order);
    const datastructure::SimplexDataView<dim, true, double, std::size_t>
        aints_view(aints.begin(), aints.dim());

    // compute transformation coeficients
    // (e.g. the one for the grad-grad term will be different from the mass
    // ones)
    vutils::for_each_idxed(
        this->m_fe_expression, [this, n_dof_loc, jac_det, &aints_view, &mapping](
                                   const auto& expr, Eigen::Index expr_id) {
          const auto coef = expr->evaluatePolyCoef(mapping);
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              for (Eigen::Index k = 0; k < coef.size(); ++k) {
                this->m_integrals(i, j, expr_id) +=
                    jac_det * coef[k] *
                    m_poly_table[expr_id](i, j, k).integrate(aints_view);
              }
            }
          }
        });

    const auto eints_data = eints.begin();
    const auto slice_dim = aints.dim();
    // TODO: prepare and use neighbour cell
    vutils::for_each_idxed(
        this->m_fe_expression_face,
        [this, n_dof_loc, jac_det, eints_data, slice_dim, &mapping, &cell](
            const auto& expr, Eigen::Index expr_id) {
          // TODO: apply nanson rule
          const auto coef = expr->evaluatePolyCoef(mapping);
          const auto nfaces = cell.nfaces();
          for (Eigen::Index face_id = 0; face_id < nfaces; ++face_id) {
            const datastructure::SimplexDataView<dim, true, double, std::size_t>
                eints_view(eints_data + face_id * slice_dim, slice_dim);
            for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
              for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
                for (Eigen::Index k = 0; k < coef.size(); ++k) {
                  this->m_face_integrals(i, j, face_id, expr_id) +=
                      jac_det * coef[k] *
                      m_poly_table[expr_id](i, j, k).integrate(eints_view);
                }
              }
            }
          }
        });
  }

 protected:
  fe::FeValues<dim> m_fe_values;
  // poly table for the volume expressions
  std::array<Eigen::Tensor<PolyType, 3>, s_n_expr> m_poly_table;
  // poly table for the face expressions
  Eigen::Tensor<PolyType, 3> m_poly_table_face;
  Eigen::Vector<double, -1> m_poly_comps_coef;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
