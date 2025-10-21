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

#ifndef VULPES_FE_FE_SPACES_FE_VEM_HPP_
#define VULPES_FE_FE_SPACES_FE_VEM_HPP_

#include <iostream>
#include <memory>
#include <tuple>
#include <vector>

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/sparse_polynomial.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace fe {

/**
 * @brief Virtual Element Method FE Space on polytopal elements
 *
 * @warning This FE Space is still experimental and not all features are
 * implemented.
 *
 * @details The idea of VEM finite element space is that it is duty of this
 * class to compute the extra matrices needed during the assembly of the global
 * system (like the matrices D, B and the moment projection). To fullfill this
 * task the class can inject in an integrator extra weak forms (FeExpressions)
 * that are used to compute these matrices.
 */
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
  using fast_int_t = uint8_t;
  using Monomial = monomial::Monomial<Dim, fast_int_t, fast_float_t, false>;
  // this type is needed to work with the qfree integrator
  using PolynomialFast =
      polynomial::SparsePolynomial<Dim, fast_int_t, double, false>;
  using Polynomial = PolynomialFast;
  // TODO: we do not actually need the full mass matrix like expressed here
  // but just the first binomial(order+dim, dim) rows to build D
  using ExtraExpression0 =
      fe::FeExpressionProduct<Dim, MyTrialFunction, MyTestFunction>;
  using ExtraExpressionTuple = std::tuple<ExtraExpression0*>;

  enum ExtraMatrices { MatrixD = 0, MatrixB = 1, MomentProjection = 2 };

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
      const auto exp_int_32_t = monomial::getMonomial<Dim, int32_t>(k);
      std::array<fast_int_t, Dim> exp_fast_int;
      for (std::size_t d = 0; d < Dim; ++d) {
        exp_fast_int[d] = exp_int_32_t[d];
      }
      m_monos.emplace_back(exp_fast_int, 1.0);
      m_polys_fast.emplace_back(m_monos.back());
    }
    // store internal Lobatto points
    m_lobatto_rule = *qrule::QuadratureLibrary<1, fast_float_t>::getRule(
        qrule::TensorLobatto, order + 1);
    // compute the laplacian of the monomials for the matrix B
    for (const auto& poly : m_monos) {
      m_monos_grad.push_back(poly.gradient());
      m_monos_lapl.emplace_back();
      for (std::size_t d = 0; d < Dim; ++d) {
        m_monos_lapl.back()[d] = m_monos_grad.back()[d].derivative(d);
      }
    }
  }

  inline static constexpr FeType elemType() { return FeType::Poly; };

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
    std::cout << "n_cum_dofs: " << n_cum_dofs << std::endl;
    return n_cum_dofs;
  }

  template <typename IndexType>
  std::array<Eigen::Matrix<fast_float_t, -1, -1>, 3> computeExtraMatrices(
      const geometry::Cell<Dim, fast_float_t, IndexType>& cell,
      const Eigen::TensorMap<const Eigen::Tensor<fast_float_t, 3>>& integrals)
      const {
    assert(
        std::abs(cell.measure() - integrals(0, 0, 0)) <
        1e-14 * std::abs(cell.measure()));
    const auto n_cum_dofs = computeNumDofs<IndexType>(cell);
    const auto matrix_D =
        computeMatrixD<IndexType>(cell, integrals, n_cum_dofs);
    const auto matrix_B = computeMatrixB<IndexType>(cell, n_cum_dofs);
    const auto moment_prj =
        computeMomentProjection(matrix_D, n_cum_dofs[0], integrals);
    return {matrix_D, matrix_B, moment_prj};
  }

  const auto& getBasis() const { return m_polys_fast; }
  const auto& getBasisFast() const { return m_polys_fast; }

  template <typename CellType>
  static auto getMapping(const CellType& cell) {
    using geometry::CartesianMapping;
    const Eigen::Vector<double, Dim> stretches =
        Eigen::Vector<double, Dim>::Constant(Dim, cell.diameter());
    return CartesianMapping<double, Dim>{stretches, cell.barycenter()};
  };

 protected:
  template <typename IndexType>
  Eigen::Matrix<fast_float_t, -1, -1> computeMatrixD(
      const geometry::Cell<Dim, fast_float_t, IndexType>& cell,
      const Eigen::TensorMap<const Eigen::Tensor<fast_float_t, 3>>& integrals,
      const std::array<Eigen::Index, Dim + 1>& n_cum_dofs) const;

  template <typename IndexType>
  Eigen::Matrix<fast_float_t, -1, -1> computeMatrixB(
      const geometry::Cell<Dim, fast_float_t, IndexType>& cell,
      const std::array<Eigen::Index, Dim + 1>&) const;

  Eigen::Matrix<fast_float_t, -1, -1> computeMomentProjection(
      const Eigen::Matrix<fast_float_t, -1, -1>& matrix_D,
      Eigen::Index n_vtxs,
      const Eigen::TensorMap<const Eigen::Tensor<fast_float_t, 3>>& integrals)
      const;

  std::vector<PolynomialFast> m_polys_fast;
  std::vector<Monomial> m_monos;
  std::vector<Eigen::Vector<Monomial, Dim>> m_monos_grad;
  std::vector<Eigen::Vector<Monomial, Dim>> m_monos_lapl;

  std::unique_ptr<MyTrialFunction> m_trial;
  std::unique_ptr<MyTestFunction> m_test;
  std::unique_ptr<ExtraExpression0> m_extra_expr_0;

  std::tuple<ExtraExpression0*> m_extra_expr;

  qrule::QuadratureRule1D<fast_float_t> m_lobatto_rule;
};

template <std::size_t Dim>
Eigen::Matrix<typename FeSpaceVEM<Dim>::fast_float_t, -1, -1>
FeSpaceVEM<Dim>::computeMomentProjection(
    const Eigen::Matrix<fast_float_t, -1, -1>& matrix_D,
    Eigen::Index n_vtxs,
    const Eigen::TensorMap<const Eigen::Tensor<fast_float_t, 3>>& integrals)
    const {
  const Eigen::Index ndofs = m_monos.size();
  Eigen::Matrix<fast_float_t, -1, -1> prj(1, ndofs);
  if (this->m_order > 1) {
    // integral projection
    for (Eigen::Index i = 0; i < ndofs; ++i) {
      prj(i) = integrals(i, 0, 0) / integrals(0, 0, 0);
    }
  } else {
    // vertex average projection
    prj.setZero();
    for (Eigen::Index i = 0; i < ndofs; ++i) {
      for (Eigen::Index j = 0; j < n_vtxs; ++j) {
        prj(i) += matrix_D(j, i);
      }
      prj(i) /= n_vtxs;
    }
  }
  return prj;
}

template <std::size_t Dim>
template <typename IndexType>
Eigen::Matrix<typename FeSpaceVEM<Dim>::fast_float_t, -1, -1>
FeSpaceVEM<Dim>::computeMatrixD(
    const geometry::Cell<Dim, fast_float_t, IndexType>& cell,
    const Eigen::TensorMap<const Eigen::Tensor<fast_float_t, 3>>& integrals,
    const std::array<Eigen::Index, Dim + 1>& n_cum_dofs) const {
  const Eigen::Index n_basis = m_monos.size();
  const auto n_dofs = n_cum_dofs.back();
  Eigen::Matrix<fast_float_t, -1, -1> matrix_D(n_dofs, n_basis);
  // fill vtx dof, just evaluate the monomials on vtxs
  for (Eigen::Index i = 0; i < n_cum_dofs[0]; ++i) {
    for (Eigen::Index j = 0; j < n_basis; ++j) {
      matrix_D(i, j) = m_monos[j].evaluate(cell.vtxs().col(i));
    }
  }
  // fill edge dof
  if (this->m_order > 1) {
    const auto n_edges = cell.nedges();
    for (Eigen::Index i = n_cum_dofs[0]; i < n_cum_dofs[1]; ++i) {
      // index of the edge dof
      const auto iloc = i - n_cum_dofs[0];
      // vtxs are sorted accordingly to the edges in 2D
      // thus they have the same numbering
      Eigen::Index pt1_id = iloc / (this->m_order - 1);
      Eigen::Index pt2_id = (pt1_id + 1) % n_edges;
      if constexpr (Dim == 3) {
        // in 3D we pass from edge numbering to vtx
        pt1_id = cell.edges()[pt1_id][0];
        pt2_id = cell.edges()[pt1_id][1];
      }
      // internal dof index for this edge
      const auto k = iloc % (this->m_order - 1);
      // [0, 1] local parametrization of the edge
      const auto t = m_lobatto_rule.nodes[k + 1].point[0];
      // recover the point in space as convex combination
      const Eigen::Vector<fast_float_t, Dim> dof_pt =
          t * cell.vtxs().col(pt1_id) + (1.0 - t) * cell.vtxs().col(pt2_id);
      // evaluate on the point on the edge for each basis function
      for (Eigen::Index j = 0; j < n_basis; ++j) {
        matrix_D(i, j) = m_monos[j].evaluate(dof_pt);
      }
    }
    // fill face dof
    // TODO
    // fill volume dof, use the mass integral injected in the integrator
    const auto meausure = cell.measure();
    for (Eigen::Index i = n_cum_dofs[Dim - 1]; i < n_cum_dofs[Dim]; ++i) {
      for (Eigen::Index j = 0; j < n_basis; ++j) {
        const auto iloc = i - n_cum_dofs[Dim - 1];
        matrix_D(i, j) = integrals(iloc, j, 0) / meausure;
      }
    }
  }
  return matrix_D;
}

template <std::size_t Dim>
template <typename IndexType>
Eigen::Matrix<typename FeSpaceVEM<Dim>::fast_float_t, -1, -1>
FeSpaceVEM<Dim>::computeMatrixB(
    const geometry::Cell<Dim, fast_float_t, IndexType>& cell,
    const std::array<Eigen::Index, Dim + 1>& n_cum_dofs) const {
  const Eigen::Index n_basis = m_monos.size();
  const auto n_dofs = n_cum_dofs.back();
  Eigen::Matrix<fast_float_t, -1, -1> matrix_B =
      decltype(matrix_B)::Zero(n_basis, n_dofs);
  const auto meausure = cell.measure();
  const auto h = cell.diameter();
  const auto h2 = h * h;
  if (this->m_order > 1) {
    // compute contribution of the laplacian
    for (Eigen::Index i = 0; i < n_basis; ++i) {
      // for each monomial in the laplacian
      for (std::size_t d = 0; d < Dim; ++d) {
        // find the j-th dof corresponding to this monomial
        const auto& lapl_mono = m_monos_lapl[i][d];
        const auto linear_mono_id = monomial::getLinearIndex(lapl_mono.exp());
        // add the offset of the other dofs
        const auto j = n_cum_dofs[Dim - 1] + linear_mono_id;
        // the h2 factor come from the double derivative in the computation
        // of the coefficients, not from the change of variable
        matrix_B(i, j) -= meausure * lapl_mono.coef() / h2;
      }
    }
  }
  // compute the edges contribution
  if constexpr (Dim == 2) {
    // we compute the edge integrals **without** a change of variable
    const Eigen::Matrix<fast_float_t, -1, -1> unit_normals = cell.normals();
    // loop on each vtx of the cell
    // or to be more precise on each dof associated to a vertex
    // indeed, j indicates the index of the basis function that is non-zero here
    for (Eigen::Index j = 0; j < n_cum_dofs[0]; ++j) {
      // the evaluation of the basis in this point influences
      // two edges integrals (since the vtx is shared among the two)
      // find the two edges to which this vertex belongs to
      const auto edge_id1 = (j + cell.nfaces() - 1) % cell.nfaces();
      const auto edge_id2 = j;
      // find the two points that compose the two edges
      // <pt_prev_id> --- <j> --- <pt_next_id>
      const auto pt_prev_id = edge_id1;
      const auto pt_next_id = (j + 1) % cell.nfaces();
      // compute the jacobian (norm) or each edge and rescale the
      // lobatto weight accordingly (for the numerical integration)
      const Eigen::Vector<fast_float_t, Dim> pt = cell.vtxs().col(j);
      const auto jac1 = (pt - cell.vtxs().col(pt_prev_id)).norm();
      const auto jac2 = (pt - cell.vtxs().col(pt_next_id)).norm();
      const auto weight1 = m_lobatto_rule.nodes[0].weight * jac1;
      const auto weight2 = m_lobatto_rule.nodes[0].weight * jac2;
      // integrate the dot(grad(u), n)
      // by definition of the basis func, only on one GL the basis is non-zero
      for (Eigen::Index i = 1; i < n_basis; ++i) {
        for (std::size_t d = 0; d < Dim; ++d) {
          const auto mono_eval = m_monos_grad[i][d].evaluate(pt);
          matrix_B(i, j) += weight1 * mono_eval * unit_normals(d, edge_id1);
          matrix_B(i, j) += weight2 * mono_eval * unit_normals(d, edge_id2);
        }
      }
    }
    // we do the same of the above but now we loop on
    // nodes internal to the edge, or better the basis functions
    // associated to them
    if (this->m_order > 1) {
      for (Eigen::Index j = n_cum_dofs[0]; j < n_cum_dofs[1]; ++j) {
        // find edge id, weight and physical extrema defining the edge
        const auto jloc = j - n_cum_dofs[0];
        const auto edge_id = jloc / (this->m_order - 1);
        const auto weight_id = jloc % (this->m_order - 1);
        const auto pt1_id = edge_id;
        const auto pt2_id = (edge_id + 1) % cell.nfaces();
        const Eigen::Vector<fast_float_t, Dim> pt1 = cell.vtxs().col(pt1_id);
        const Eigen::Vector<fast_float_t, Dim> pt2 = cell.vtxs().col(pt2_id);
        // find the parametric coordinate of the node
        const auto t = m_lobatto_rule.nodes[weight_id + 1].point[0];
        // find the physical point of the node
        const Eigen::Vector<fast_float_t, Dim> pt = t * pt1 + (1.0 - t) * pt2;
        // compute the jacobian (norm) of the edge and rescale accordingly
        const auto jac = (pt1 - pt2).norm();
        const auto weight = m_lobatto_rule.nodes[weight_id + 1].weight * jac;
        // integrate the dot(grad(u), n)
        // by definition of the basis func, only on one GL the basis is non-zero
        for (Eigen::Index i = 1; i < n_basis; ++i) {
          for (std::size_t d = 0; d < Dim; ++d) {
            const auto mono_eval = m_monos_grad[i][d].evaluate(pt);
            matrix_B(i, j) += weight * mono_eval * unit_normals(d, edge_id);
          }
        }
      }
    }
  }
  // first line is the projector P_0(\phi)
  if (this->m_order == 1) {
    const auto n_vtxs = static_cast<fast_float_t>(cell.vtxs().cols());
    matrix_B.row(0).array() = 1.0 / n_vtxs;
  } else {
    matrix_B(0, n_cum_dofs[Dim - 1]) = 1.0;
  }
  return matrix_B;
}

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_VEM_HPP_
