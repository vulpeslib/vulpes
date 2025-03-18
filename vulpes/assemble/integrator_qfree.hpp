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
  // when considering the neighbour polynomial, the basis polynomial
  // is lifted in a higher dimensional space to account for the mapping
  // into the neigh bounding box (2*dim extra dimensions: diag(J) + transl)
  using PolyTypeLifted =
      std::decay_t<decltype(PolyType{}.template liftDimension<0, 2 * dim>())>;
  using index_t = typename MeshType::index_t;

  WeakFormIntegratorQFree(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, dof_handler, fe_expression, fe_expression_face) {
    const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

    vutils::for_each_idxed(
        fe_expression, [this, n_dof_loc](const auto& expr, std::size_t idx) {
          constexpr Eigen::Index NumPolyComps =
              std::decay_t<decltype(expr->evaluatePoly(
                  m_fe_values, 0, 0))>::ColsAtCompileTime;
          m_poly_table[idx].resize(n_dof_loc, n_dof_loc, NumPolyComps);
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              const Eigen::Vector<PolyType, NumPolyComps> poly_comps =
                  expr->evaluatePoly(m_fe_values, i, j)
                      .unaryExpr([](const auto& p) {
                        return p.template to<double>();
                      });
              for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                m_poly_table[idx](i, j, k) = poly_comps[k];
              }
            }
          }
        });

    vutils::for_each_idxed(
        fe_expression_face,
        [this, n_dof_loc](const auto& expr, std::size_t idx) {
          using PolyMatType =
              std::decay_t<decltype(expr->evaluatePoly(m_fe_values, 0, 0))>;
          constexpr Eigen::Index NumPolyComps = PolyMatType::ColsAtCompileTime;
          constexpr auto expr_poly_dim = PolyMatType::Scalar::dim;
          if constexpr (expr_poly_dim == dim) {
            m_poly_table_face[idx].resize(n_dof_loc, n_dof_loc, NumPolyComps);
          } else {
            m_poly_table_face_lifted[idx].resize(
                n_dof_loc, n_dof_loc, NumPolyComps);
          }

          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              using ExprPolyType = std::conditional_t<
                  expr_poly_dim == dim, PolyType, PolyTypeLifted>;
              const Eigen::Vector<ExprPolyType, NumPolyComps> poly_comps =
                  expr->evaluatePoly(m_fe_values, i, j)
                      .unaryExpr([](const auto& p) {
                        return p.template to<double>();
                      });
              for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                if constexpr (expr_poly_dim == dim) {
                  m_poly_table_face[idx](i, j, k) = poly_comps[k];
                } else {
                  m_poly_table_face_lifted[idx](i, j, k) = poly_comps[k];
                }
              }
            }
          }
        });
  }

  void integrate(index_t cell_id) {
    this->m_integrals.setZero();
    this->m_face_integrals.setZero();
    const Eigen::Index n_dof_loc = this->m_fe_space.getBasis().size();

    // TODO: cache cell
    constexpr auto cell_options = FeType::cellInitOptions();
    if (!this->m_cells[cell_id]) {
      this->m_cells[cell_id] =
          std::make_unique<geometry::Cell<dim, double, index_t>>(
              this->m_mesh, cell_id, cell_options);
    }
    auto& cell = *this->m_cells[cell_id];
    const auto mapping = this->m_fe_space.getMapping(cell);
    // map cell to reference element
    mapping.transformInv_(cell.vtxs());
    const double jac_det = mapping.jacobianDet({});
    const auto jac = mapping.getJacobian();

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
        this->m_fe_expression,
        [this, n_dof_loc, jac_det, &aints_view, &mapping](
            const auto& expr, Eigen::Index expr_id) {
          using PolyMatType =
              std::decay_t<decltype(expr->evaluatePoly(m_fe_values, 0, 0))>;
          constexpr Eigen::Index NumPolyComps = PolyMatType::ColsAtCompileTime;
          const auto coef = expr->evaluatePolyCoef(mapping);
          for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
            for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
              for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                this->m_integrals(i, j, expr_id) +=
                    jac_det * coef[k] *
                    m_poly_table[expr_id](i, j, k).integrate(aints_view);
              }
            }
          }
        });

    const auto eints_data = eints.begin();
    const auto slice_dim = aints.numel();
    vutils::for_each_idxed(
        this->m_fe_expression_face,
        [this, n_dof_loc, jac_det, &jac, eints_data, slice_dim, &mapping,
         &cell](const auto& expr, Eigen::Index expr_id) {
          using PolyMatType =
              std::decay_t<decltype(expr->evaluatePoly(m_fe_values, 0, 0))>;
          constexpr Eigen::Index NumPolyComps = PolyMatType::ColsAtCompileTime;
          if (expr->computeUpdateFlags() & fe::UpdateNeighborValues) {
            std::cout << "skipping due to needing neigh, TBI" << std::endl;
            return;
          }
          const auto nfaces = cell.nfaces();
          for (Eigen::Index face_id = 0; face_id < nfaces; ++face_id) {
            const datastructure::SimplexDataView<dim, true, double, std::size_t>
                eints_view(eints_data + face_id * slice_dim, slice_dim);
            const Eigen::Vector<double, dim> ns =
                cell.normals().col(face_id).normalized();
            const Eigen::Vector<double, dim> Ans = jac.array() * ns.array();
            m_fe_values.setFaceNormal(ns);
            // do precomputations for fe expression
            expr->precompute(m_fe_values, this->m_cells);
            // coef depends on the face
            const auto coef = expr->evaluatePolyCoef(mapping);
            const double nanson = 1.0 / Ans.norm();
            for (Eigen::Index i = 0; i < n_dof_loc; ++i) {
              for (Eigen::Index j = 0; j < n_dof_loc; ++j) {
                for (Eigen::Index k = 0; k < NumPolyComps; ++k) {
                  const double tmp =
                      jac_det * coef[k] * nanson *
                      m_poly_table_face[expr_id](i, j, k).integrate(eints_view);
                  this->m_face_integrals(i, j, expr_id) += tmp;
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
  std::array<Eigen::Tensor<PolyType, 3>, s_n_face_expr> m_poly_table_face;
  std::array<Eigen::Tensor<PolyTypeLifted, 3>, s_n_face_expr>
      m_poly_table_face_lifted;
  Eigen::Vector<double, -1> m_poly_comps_coef;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_QFREE_HPP_
