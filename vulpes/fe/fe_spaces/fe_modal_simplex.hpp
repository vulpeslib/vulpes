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

#ifndef VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_
#define VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_

#include <Eigen/Dense>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/polynomials/sparse_polynomial.hpp"

namespace vulpes {
namespace fe {

namespace internal {

template <typename T>
T jacobiP(const T &x, std::size_t alpha, std::size_t beta, std::size_t N) {
  const auto n = x.size();

  const T gamma0 = vmath::pow(T(2.0), alpha + beta + 1) / T(alpha + beta + 1) *
                   vmath::gamma(alpha + 1) * vmath::gamma(beta + 1) /
                   vmath::gamma(alpha + beta + 1);

  T jacobi_old_old = 1.0 / vmath::sqrt(gamma0);

  if (N == 0) {
    return jacobi_old_old;
  }

  const T gamma1 = T(alpha + 1) * T(beta + 1) / T(alpha + beta + 3) * gamma0;
  T jacobi_old = (T(alpha + beta + 2) * x / 2.0 + T(alpha - beta) / 2.0) /
                 vmath::sqrt(gamma1);

  if (N == 1) {
    return jacobi_old;
  }

  T aold = 2.0 / T(2 + alpha + beta) *
           vmath::sqrt(T(T(alpha + 1) * T(beta + 1) / T(alpha + beta + 3)));
  T jacobi;
  for (std::size_t i = 0; i < N - 1; ++i) {
    const T h1 = 2 * (i + 1) + alpha + beta;
    const T anew =
        T(2.0) / T(h1 + 2.0) *
        vmath::sqrt(T((i + 2) * (i + 2 + alpha + beta) * (i + 2 + alpha) *
                      (i + 2 + beta) / T((h1 + 1.0) * (h1 + 3.0))));
    const T bnew = -T(alpha * alpha - beta * beta) / T(h1 * (h1 + 2));
    jacobi = (x - bnew) * jacobi_old - aold * jacobi_old_old;
    jacobi /= anew;

    aold = anew;
  }

  return jacobi;
}

template <typename T>
T simplex2DP(const Eigen::Vector<T, 2> &ab,
             const std::array<std::size_t, 2> &ij) {
  const T h1 = jacobiP(ab[0], 0, 0, ij[0]);
  const T h2 = jacobiP(ab[1], 2 * ij[0] + 1, 0, ij[1]);
  return vmath::sqrt(T(2.0)) * h1 * h2 * T(vmath::pow(T(1 - ab[1]), ij[0]));
}

template <typename T>
T simplex3DP(const Eigen::Vector<T, 3> &abc,
             const std::array<std::size_t, 3> &ijk) {
  const T h1 = jacobiP(a, 0, 0, ij[0]);
  const T h2 = jacobiP(b, 2 * ij[0] + 1, 0, ij[1]);
  const T h3 = jacobiP(c, 2 * (ij[0] + ij[1]) + 2, 0, ij[2]);
  return T(2) * vmath::sqrt(T(2.0)) * h1 * h2 *
         T(vmath::pow(T(1 - abc[1]), ij[0])) * h3 *
         vmath::pow(T(1 - abc[2]), ij[0] + ij[1]);
}

template <typename T>
inline Eigen::Vector<T, 2> rs2ab(const Eigen::Vector<T, 2> &rs) {
  if (rs[1] == T(1)) {
    return {T(-1), rs[1]};
  }
  return {2 * (1 + rs[0]) / (T(1) - rs[1]) - 1, rs[1]};
}

template <typename T>
inline Eigen::Vector<T, 3> rst2abc(const Eigen::Vector<T, 3> &rst) {
  const T a = (rst[1] + rst[2] != T(0))
                  ? 2 * (1 + rst[0]) / (-rst[1] - rst[2]) - 1
                  : -1;
  const T b = (rst[2] != T(1)) ? 2 * (1 + rst[1]) / (1 - rst[2]) - 1 : -1;
  return {a, b, rst[2]};
}

template <typename T, std::size_t Dim>
Eigen::Vector<T, Dim> evalSimplex(const Eigen::Vector<T, 3> &x, std::size_t n) {
  if constexpr (Dim == 1) {
    return jacobiP(x[0], n) * vmath::sqrt(T(2.0 / T(2 * n + 1)));
  } else if constexpr (Dim == 2) {
    return simplex2DP(rs2ab(x), monomial::getMonomial2D<std::size_t>(n));
  } else if constexpr (Dim == 3) {
    return simplex3DP(rst2abc(x), monomial::getMonomial3D<std::size_t>(n));
  } else {
    static_assert(Dim * 0 && "evalSimplex not implemented for this Dim");
  }
}

template <typename T, std::size_t Dim>
Eigen::Vector<T, -1> interpolateFunctionAtNodes(
    const std::vector<Eigen::Vector<T, Dim>> &nodes,
    const std::function<T(const Eigen::Vector<T, Dim> &)> &f, std::size_t deg) {
  const std::size_t n_monomials = vmath::binomial(deg + Dim, Dim);
  Eigen::Matrix<T, -1, -1> vandermonde =
      decltype(vandermonde)::Ones(nodes.size(), n_monomials);
  for (std::size_t j = 0; j < n_monomials; ++j) {
    const auto exps = monomial::getMonomial<Dim, std::size_t>(j);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      const auto &pt = nodes[i];
      for (std::size_t d = 0; d < Dim; ++d) {
        vandermonde(i, j) *= vmath::pow(pt[d], exps[d]);
      }
    }
  }
  Eigen::Vector<T, -1> evals(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    evals(i) = f(nodes[i]);
  }

  if constexpr (std::is_same_v<T, double>) {
    const auto cond = internal::conditionNumber(V);
    std::cout << "cond est: " << cond << std::endl;
    // check FullPivHouseholderQR
    Eigen::ColPivHouseholderQR<decltype(vandermonde)> qr_decomp(matrix);
    Eigen::Vector<T, -1> coef = qr_decomp.solve(evals);
    Eigen::Vector<T, -1> res = vandermonde * coef - evals;
    std::cout << "residual: " << res.norm() << std::endl;
    return coef;
  } else {
    Eigen::PartialPivLU<decltype(vandermonde)> lu_decomp(vandermonde);
    Eigen::Vector<T, -1> coef = lu_decomp.solve(evals);
    Eigen::Vector<T, -1> res = vandermonde * coef - evals;
    std::cout << "residual: " << res.norm() << std::endl;
    return coef;
  }
}

}  // namespace internal

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_
