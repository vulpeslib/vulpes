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

#ifndef VULPES_QUADRATURE_FRUGAL_HPP_
#define VULPES_QUADRATURE_FRUGAL_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "vulpes/datastructure/tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qfree {

namespace internal {
template <typename FloatType, std::size_t Dim>
std::tuple<
    Eigen::Matrix<FloatType, -1, -1>,
    Eigen::Matrix<FloatType, -1, -1>,
    Eigen::Matrix<FloatType, Dim, -1>>
vandermondeDecomposition(std::size_t order) {
  const auto gl_rule = qrule::gmpGaussLegendreQuadrature(order + 1, 256);

  const std::size_t n_pts = vmath::pow(order + 1, Dim);
  const std::size_t n_monomials = vmath::binomial(order + Dim, Dim);

  Eigen::Matrix<FloatType, -1, -1> vandermondeT(n_monomials, n_pts);
  Eigen::Matrix<FloatType, Dim, -1> pts(Dim, n_pts);

  for (std::size_t j = 0; j < n_pts; ++j) {
    // write `j` in radix `order + 1` to find the cartesian index of the point
    std::size_t idx = j;
    for (std::size_t d = 0; d < Dim; ++d) {
      pts(d, j) = vmath::to<FloatType>(
          gl_rule.nodes[order - (idx % (order + 1))].point[0]);
      idx /= (order + 1);
    }
    for (std::size_t i = 0; i < n_monomials; ++i) {
      const auto exp = monomial::getMonomial<Dim, std::size_t>(i);
      FloatType monomial = 1;
      for (std::size_t d = 0; d < Dim; ++d) {
        monomial *= vmath::pow(pts(d, j), exp[d]);
      }
      vandermondeT(i, j) = monomial;
    }
  }
  Eigen::ColPivHouseholderQR<decltype(vandermondeT)> qr(vandermondeT);
  Eigen::Matrix<FloatType, -1, -1> Q = qr.householderQ();
  Eigen::Matrix<FloatType, -1, -1> R =
      qr.matrixQR().template triangularView<Eigen::Upper>();
  Eigen::VectorXi permutationIndices = qr.colsPermutation().indices();
  Eigen::Matrix<FloatType, -1, -1> R_truncated =
      R.block(0, 0, n_monomials, n_monomials);
  Eigen::Matrix<FloatType, Dim, -1> pts_truncated =
      pts(Eigen::placeholders::all, permutationIndices.head(n_monomials));

  return std::tuple(Q, R_truncated, pts_truncated);
}
}  // namespace internal

template <typename FloatType, typename IndexType, std::size_t Dim>
qrule::QuadratureRule<FloatType, Dim> computeFrugalQuadrature(
    datastructure::SimplexDataView<Dim, true, FloatType, IndexType> integrals) {
  using MatrixType = Eigen::Matrix<FloatType, -1, -1>;
  using QRType = std::tuple<MatrixType, MatrixType, MatrixType>;
  static std::vector<QRType> s_vandermonde_collection;
  static std::vector<bool> s_vandermonde_collection_built;
  assert(integrals.dim() > 0);
  const std::size_t order = integrals.dim() - 1;
  if (s_vandermonde_collection.size() <= order) {
    s_vandermonde_collection.resize(order + 1);
    s_vandermonde_collection_built.resize(order + 1, false);
  }
  if (!s_vandermonde_collection_built[order]) {
    s_vandermonde_collection_built[order] = true;
    s_vandermonde_collection[order] =
        internal::vandermondeDecomposition<FloatType, Dim>(order);
  }
  const auto& [Q, R, pts] = s_vandermonde_collection[order];
  const Eigen::Map<const Eigen::Vector<FloatType, -1>> integral_map(
      integrals.begin(), integrals.numel());
  assert(integrals.numel() == pts.cols());
  const Eigen::Vector<FloatType, -1> y =
      R.template triangularView<Eigen::Upper>().solve(
          Q.transpose() * integral_map);

  qrule::QuadratureRule<FloatType, Dim> rule;
  rule.degree = order;
  for (int64_t i = 0; i < pts.cols(); ++i) {
    std::array<FloatType, Dim> pt;
    for (std::size_t d = 0; d < Dim; ++d) {
      pt[d] = pts(d, i);
    }
    rule.nodes.emplace_back(pt, y(i));
  }
  return rule;
}

}  // namespace qfree
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_FRUGAL_HPP_
