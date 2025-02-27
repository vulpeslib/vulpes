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

#ifndef VULPES_FE_FE_SPACES_FE_SCALED_MONOMIALS_HPP_
#define VULPES_FE_FE_SPACES_FE_SCALED_MONOMIALS_HPP_

#include <unsupported/Eigen/CXX11/Tensor>
#include <vector>

#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim>
class FeSpaceVEM : public FeSpaceBase<
                       Dim,
                       internal::real_t,
                       DofPolicyFeSpaceVEM<Dim>,
                       FeSpaceVEM<Dim>> {
 public:
  using fast_float_t = double;
  using MyTrialFunction = fe::TrialFunction<FeSpaceVEM>;
  using MyTestFunction = fe::TestFunction<FeSpaceVEM>;

  using Polynomial = monomial::Monomial<Dim, int32_t, fast_float_t, false>;
  // TODO: we do not actually need the full mass matrix like expressed here
  // but just the first binomial(order+dim, dim) rows to build D
  using ExtraExpression0 =
      fe::FeExpressionProduct<Dim, MyTrialFunction, MyTestFunction>;
  using ExtraExpressionTuple = std::tuple<ExtraExpression0*>;

  enum ExtraMatrices { MatrixD = 0, MatrixB = 1 };

  explicit FeSpaceVEM(std::size_t order)
      : FeSpaceBase<
            Dim,
            internal::real_t,
            DofPolicyFeSpaceVEM<Dim>,
            FeSpaceVEM<Dim>>(order) {
    // define the extra expression
    m_trial = std::make_unique<MyTrialFunction>(*this);
    m_test = std::make_unique<MyTestFunction>(*this);
    m_extra_expr_0 = std::make_unique<ExtraExpression0>((*m_trial) * (*m_test));
    m_extra_expr = std::tuple(m_extra_expr_0.get());
    // build the basis
    for (std::size_t k = 0; k < vmath::binomial(order + Dim, Dim); ++k) {
      m_polys.emplace_back(monomial::getMonomial<Dim, int32_t>(k), 1.0);
    }
    // store internal Lobatto points
    if (order > 1) {
      m_lobatto_rule = *qrule::QuadratureLibrary<1, fast_float_t>::getRule(
          qrule::TensorLobatto, order + 1);
    }
    // compute the laplacian of the monomials for the matrix B
    for (const auto& poly : m_polys) {
      m_polys_grad.push_back(poly.gradient());
      m_polys_lapl.emplace_back();
      for (std::size_t d = 0; d < Dim; ++d) {
        m_polys_lapl.back()[d] = m_polys_grad.back()[d].derivative(d);
      }
    }
  }

  inline static constexpr FeType elemType() {  //
    return FeType::Poly;
  };

  const auto& getExtraExpression() const { return m_extra_expr; }

  inline static constexpr geometry::CellInitOptionsType cellInitOptions() {
    return geometry::CellInitFaces | geometry::CellInitBarycenter |
           geometry::CellInitDiameter | geometry::CellInitNormals;
  };

  template <typename IndexType>
  std::array<Eigen::Index, Dim + 1> computeNumDofs(
      const geometry::Cell<Dim, fast_float_t, IndexType>& cell) const {
    std::array<Eigen::Index, Dim + 1> n_cum_dofs = {0};
    n_cum_dofs[0] = cell.vtxs().cols();
    const auto order = this->m_order;
    if constexpr (Dim == 2) {
      // edge dofs
      n_cum_dofs[1] = n_cum_dofs[0] + cell.nfaces() * (order - 1);
    } else if constexpr (Dim == 3) {
      // edge dofs
      n_cum_dofs[1] = n_cum_dofs[0] + cell.edges().size() * (order - 1);
      // face dofs
      n_cum_dofs[2] =
          n_cum_dofs[1] +
          cell.nfaces() *
              ((order > 1) ? vmath::binomial(order + Dim - 3, Dim - 1) : 0);
    }
    // volume dofs
    n_cum_dofs[Dim] = n_cum_dofs[Dim - 1] +
                      ((order > 1) ? vmath::binomial(order + Dim - 2, Dim) : 0);
    std::cout << "n_cum_dofs" << std::endl;
    std::cout << n_cum_dofs[0] << n_cum_dofs[1] << n_cum_dofs[2] << std::endl;
    return n_cum_dofs;
  }

  template <typename IndexType>
  std::array<Eigen::MatrixXd, 2> computeExtraMatrices(
      const geometry::Cell<Dim, fast_float_t, IndexType>& cell,
      const Eigen::TensorMap<const Eigen::Tensor<fast_float_t, 3>>& integrals)
      const {
    const Eigen::Index n_basis = m_polys.size();
    const auto n_cum_dofs = computeNumDofs<IndexType>(cell);
    const auto n_dofs = n_cum_dofs.back();
    Eigen::MatrixXd matrix_D(n_dofs, n_basis);
    std::cout << "n_dofs" << n_dofs << std::endl;
    std::cout << "n_basis" << n_basis << std::endl;
    // vtx dof
    for (Eigen::Index i = 0; i < n_cum_dofs[0]; ++i) {
      for (Eigen::Index j = 0; j < n_basis; ++j) {
        matrix_D(i, j) = m_polys[j].evaluate(cell.vtxs().col(i));
      }
    }
    Eigen::Index dof_id = cell.vtxs().size();
    if (this->m_order > 1) {
      // edge dof
      Eigen::Index n_edges = -1;
      if constexpr (Dim == 2) {
        n_edges = cell.nfaces();
      }
      if constexpr (Dim == 3) {
        n_edges = cell.edges().size();
      }
      for (Eigen::Index i = n_cum_dofs[0]; i < n_cum_dofs[1]; ++i) {
        const auto iloc = i - n_cum_dofs[0];
        Eigen::Index pt1_id = -1;
        Eigen::Index pt2_id = -1;
        if constexpr (Dim == 2) {
          pt1_id = iloc;
          pt2_id = (iloc + 1) % n_edges;
        }
        if constexpr (Dim == 3) {
          pt1_id = cell.edges()[iloc][0];
          pt2_id = cell.edges()[iloc][1];
        }
        for (std::size_t k = 0; k < this->m_order - 1; ++k) {
          const auto t = m_lobatto_rule.nodes[k + 1].point[0];
          const Eigen::Vector<fast_float_t, Dim> dof_pt =
              t * cell.vtxs().col(pt1_id) + (1.0 - t) * cell.vtxs().col(pt2_id);
          for (Eigen::Index j = 0; j < n_basis; ++j) {
            matrix_D(i, j) = m_polys[j].evaluate(dof_pt);
          }
        }
      }
      // face dof
      // TODO
      // volume dof
      const auto meausure = cell.measure();
      std::cout << "integrals" << std::endl;
      std::cout << integrals << std::endl;
      for (Eigen::Index i = n_cum_dofs[Dim - 1]; i < n_cum_dofs[Dim]; ++i) {
        for (Eigen::Index j = 0; j < n_basis; ++j) {
          const auto iloc = i - n_cum_dofs[Dim - 1];
          matrix_D(i, j) = integrals(iloc, j, 0) / meausure;
        }
      }
    }
    ///////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////
    // Compute B
    Eigen::MatrixXd matrix_B(n_basis, n_dofs);
    const auto volume = integrals(0, 0, 0);
    for (Eigen::Index i = 0; i < n_basis; ++i) {
      for (Eigen::Index j = 0; j < n_dofs; ++j) {
        // for each monomial in the laplacian
        // for (std::size_t d = 0; d < Dim; ++d) {
        //   if (/*dof matches lapl*/) {
        //     matrix_B(i, j) -=
        //         volume * m_polys_lapl[d].coef() /*TODO: h factor?*/;
        //   }
        //   for (each edge) {
        //     if (/*edge dof*/) {
        //       matrix_B(i, j) += m_lobatto_rule.nodes[k + 1].weight *
        //                         m_polys_grad[i][d] *
        //                         cell.normals()[d] /*TODO: h factor?*/;
        //     }
        //   }
        // }
      }
    }

    return {matrix_D, matrix_B};
  }

  const auto& getBasis() const { return m_polys; }
  const auto& getBasisFast() const { return m_polys; }

  template <typename CellType>
  static auto getMapping(const CellType& cell) {
    using geometry::CartesianMapping;
    const Eigen::Vector<double, Dim> stretches =
        Eigen::Vector<double, Dim>::Constant(Dim, cell.diameter());
    return CartesianMapping<double, Dim>{stretches, cell.barycenter()};
  };

 protected:
  std::vector<Polynomial> m_polys;
  std::vector<Eigen::Vector<Polynomial, Dim>> m_polys_grad;
  std::vector<Eigen::Vector<Polynomial, Dim>> m_polys_lapl;

  std::unique_ptr<MyTrialFunction> m_trial;
  std::unique_ptr<MyTestFunction> m_test;
  std::unique_ptr<ExtraExpression0> m_extra_expr_0;

  std::tuple<ExtraExpression0*> m_extra_expr;

  qrule::QuadratureRule1D<fast_float_t> m_lobatto_rule;
};

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_SCALED_MONOMIALS_HPP_
