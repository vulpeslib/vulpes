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

#ifndef VULPES_FE_FE_SPACES_FE_MODAL_SIMPLEX_HPP_
#define VULPES_FE_FE_SPACES_FE_MODAL_SIMPLEX_HPP_

#include <algorithm>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/polynomials/ndpolynomial.hpp"

namespace vulpes {
namespace fe {

namespace internal {

/**
 * @brief Evaluate the Jacobi Polynomial of degree N and parameters
 * (alpha,beta) at point x
 */
template <typename T>
inline T jacobiP(
    const T& x, std::size_t alpha, std::size_t beta, std::size_t N) {
  const std::size_t alpha_1 = alpha + 1;
  const std::size_t beta_1 = beta + 1;
  const std::size_t alpha_beta_1 = alpha_1 + beta;
  const T alpha_beta_1_T = T(alpha_beta_1);
  //
  const T gamma0 = T(vmath::pow(2, alpha_beta_1)) / alpha_beta_1_T *
                   T(vmath::gamma(alpha_1) * vmath::gamma(beta_1)) /
                   vmath::gamma(alpha_beta_1);
  T jacobi_old_old = 1.0 / vmath::sqrt(gamma0);
  if (N == 0) {
    return jacobi_old_old;
  }

  const T alpha_1_beta_1_T = T(alpha_1 * beta_1);
  const T alpha_beta_2_T = T(alpha_beta_1 + 1);
  const T alpha_beta_3_T = T(alpha_beta_1 + 2);
  const T _2 = T(2);
  //
  const T gamma1 = alpha_1_beta_1_T / alpha_beta_3_T * gamma0;
  T jacobi_old =
      (alpha_beta_2_T * x / 2 + (T(alpha) - T(beta)) / 2) / vmath::sqrt(gamma1);
  if (N == 1) {
    return jacobi_old;
  }

  T aold =
      _2 / alpha_beta_2_T * vmath::sqrt(T(alpha_1_beta_1_T / alpha_beta_3_T));
  T jacobi;
  for (std::size_t i = 0; i < N - 1; ++i) {
    const std::size_t h1 = 2 * (i + 1) + alpha + beta;
    const T h1_2_T = T(h1 + 2);
    const T anew = _2 / h1_2_T *
                   vmath::sqrt(
                       T(T((i + 2) * (i + 2 + alpha + beta) * (i + 2 + alpha) *
                           (i + 2 + beta)) /
                         T(h1 + 1) / T(h1 + 3)));
    const T bnew = -(T(alpha * alpha) - T(beta * beta)) / T(h1) / h1_2_T;

    jacobi = (1 / anew) * (-aold * jacobi_old_old + (x - bnew) * jacobi_old);
    aold = anew;

    jacobi_old_old = jacobi_old;
    jacobi_old = jacobi;
  }

  return jacobi;
}

/**
 * @brief Evaluate the 2D modal basis functions on simplex elements in
 * barycentric coordinates
 */
template <typename T>
T simplex2DP(
    const Eigen::Vector<T, 2>& ab, const std::array<std::size_t, 2>& ij) {
  const T h1 = jacobiP(ab[0], 0, 0, ij[0]);
  const T h2 = jacobiP(ab[1], 2 * ij[0] + 1, 0, ij[1]);
  return vmath::sqrt(T(2.0)) * h1 * h2 * T(vmath::pow(T(1 - ab[1]), ij[0]));
}

/**
 * @brief Evaluate the 3D modal basis functions on simplex elements in
 * barycentric coordinates
 */
template <typename T>
T simplex3DP(
    const Eigen::Vector<T, 3>& abc, const std::array<std::size_t, 3>& ijk) {
  const T h1 = jacobiP(abc[0], 0, 0, ijk[0]);
  const T h2 = jacobiP(abc[1], 2 * ijk[0] + 1, 0, ijk[1]);
  const T h3 = jacobiP(abc[2], 2 * (ijk[0] + ijk[1]) + 2, 0, ijk[2]);
  return T(2) * vmath::sqrt(T(2.0)) * h1 * h2 *
         T(vmath::pow(T(1 - abc[1]), ijk[0])) * h3 *
         vmath::pow(T(1 - abc[2]), ijk[0] + ijk[1]);
}

/**
 * @brief Map from (r,s) to (a,b) coordinates for 2D simplex
 */
template <typename T>
inline Eigen::Vector<T, 2> rs2ab(const Eigen::Vector<T, 2>& rs) {
  if (rs[1] == T(1)) {
    return {T(-1), rs[1]};
  }
  return {2 * (1 + rs[0]) / (T(1) - rs[1]) - 1, rs[1]};
}

/**
 * @brief Map from (r,s,t) to (a,b,c) coordinates for 3D simplex
 */
template <typename T>
inline Eigen::Vector<T, 3> rst2abc(const Eigen::Vector<T, 3>& rst) {
  const T a = (rst[1] + rst[2] != T(0))
                  ? 2 * (1 + rst[0]) / (-rst[1] - rst[2]) - 1
                  : T(-1);
  const T b = (rst[2] != T(1)) ? 2 * (1 + rst[1]) / (1 - rst[2]) - 1 : T(-1);
  return {a, b, rst[2]};
}

/**
 * @brief Evaluate the modal basis function of index n at point x in the
 * Dim-simplex
 */
template <typename T, std::size_t Dim>
T evalSimplex(const Eigen::Vector<T, Dim>& x, std::size_t n) {
  if constexpr (Dim == 1) {
    return jacobiP(x[0], 0, 0, n) * vmath::sqrt(T(2.0 / T(2 * n + 1)));
  } else if constexpr (Dim == 2) {
    return simplex2DP(rs2ab(x), monomial::getMonomial2D<std::size_t>(n));
  } else if constexpr (Dim == 3) {
    return simplex3DP(rst2abc(x), monomial::getMonomial3D<std::size_t>(n));
  } else {
    static_assert(Dim * 0 && "evalSimplex not implemented for this Dim");
  }
}

/**
 * @brief Interpolate a function f at given nodes in the Dim-simplex
 * and return the coefficients of the interpolating polynomial
 */
template <typename T, std::size_t Dim>
Eigen::Vector<T, -1> interpolateFunctionAtNodes(
    const std::vector<Eigen::Vector<T, Dim>>& nodes,
    const std::function<T(const Eigen::Vector<T, Dim>&)>& f,
    std::size_t deg) {
  using MatrixType = Eigen::Matrix<T, -1, -1>;
  const std::size_t n_monomials = vmath::binomial(deg + Dim, Dim);
  MatrixType vandermonde = MatrixType::Ones(nodes.size(), n_monomials);
  assert(vandermonde.cols() <= vandermonde.rows());
  for (std::size_t j = 0; j < n_monomials; ++j) {
    const auto exps = monomial::getMonomial<Dim, std::size_t>(j);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const auto& pt = nodes[i];
      for (std::size_t d = 0; d < Dim; ++d) {
        vandermonde(i, j) *= vmath::pow(pt[d], exps[d]);
      }
    }
  }
  Eigen::Vector<T, -1> evals(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    evals(i) = f(nodes[i]);
  }

  Eigen::ColPivHouseholderQR<MatrixType> qr_decomp(vandermonde);
  const Eigen::Vector<T, -1> coef = qr_decomp.solve(evals);
#ifndef DNDEBUG
  const Eigen::Vector<T, -1> res = vandermonde * coef - evals;
  assert(res.norm() < 1e-30);
#endif
  return coef;
}

}  // namespace internal

/**
 * @brief Modal FE Space on simplex elements
 */
template <std::size_t Dim, typename DofPolicy>
class FeSpaceModalP : public FeSpaceBase<
                          Dim,
                          internal::real_t,
                          DofPolicy,
                          FeSpaceModalP<Dim, DofPolicy>> {
 public:
  using Polynomial = polynomial::NdPolynomial<internal::real_t, Dim>;
  explicit FeSpaceModalP(std::size_t order)
      : FeSpaceBase<
            Dim,
            internal::real_t,
            DofPolicy,
            FeSpaceModalP<Dim, DofPolicy>>(order) {
    const std::size_t basis_size = vmath::binomial(order + Dim, Dim);
    for (std::size_t i = 0; i < basis_size; ++i) {
      const auto exp = monomial::getMonomial<Dim, std::size_t>(i);
      const auto sum = std::accumulate(exp.begin(), exp.end(), 0);
      const auto nodes_mpq = internal::LagrangianNodesPolicy<Dim>::computeNodes(
          std::max(sum + 1, 2));
      std::vector<Eigen::Vector<internal::real_t, Dim>> nodes;
      constexpr double delta = 0.1;
      for (const auto& pt : nodes_mpq) {
        nodes.push_back(
            pt.template cast<mpf_class>().array() /
                internal::real_t(1 - 2 * delta) +
            internal::real_t(delta));
      }
      const auto coef =
          internal::interpolateFunctionAtNodes<internal::real_t, Dim>(
              nodes,
              [&](const Eigen::Vector<internal::real_t, Dim>& x) {
                return internal::evalSimplex<internal::real_t, Dim>(x, i);
              },
              sum);

      m_polys.emplace_back(coef.size());
      for (int64_t mono_id = 0; mono_id < coef.size(); ++mono_id) {
        // get the exponents of the current monomial
        const std::array<std::size_t, Dim> exps =
            monomial::getMonomial<Dim, std::size_t>(mono_id);
        // set the coefficient of the polynomial (dimension indipendent)
        std::apply(
            [&](auto... args) {
              const auto c = vmath::to<internal::real_t>(coef(mono_id));
              const auto c_clip = vmath::abs(c) < 1e-30 ? 0.0 : c;
              m_polys.back().coef(args...) = c_clip;
            },
            exps);
      }
    }
  }

  const auto& getBasis() const { return m_polys; }

  template <typename CellType>
  inline static constexpr auto getMapping(const CellType& cell) {
    // TODO: compute simplex mapping
    return 0;
  };

 protected:
  std::vector<Polynomial> m_polys;
};

/**
 * @brief Modal DiscontinuousLegendre FE Space on simplex elements with optimal
 * conditioning for simplex elements
 */
template <std::size_t Dim>
using FeSpaceModalLegendreDP = FeSpaceModalP<Dim, DofPolicyFeSpaceDP<Dim>>;

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_MODAL_SIMPLEX_HPP_
