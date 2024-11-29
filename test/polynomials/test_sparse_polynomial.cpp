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

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <numeric>

#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/polynomials/sparse_polynomial.hpp"

namespace vulpes {
namespace polynomial {

template <typename T, std::size_t... Indexes>
auto make_array_from_vector_impl(
    const std::vector<T>& vec,
    const std::array<std::size_t, sizeof...(Indexes)>& indices,
    std::index_sequence<Indexes...>) {
  return std::array<const T*, sizeof...(Indexes)>{&vec[indices[Indexes]]...};
}

// Main function to generate the array
template <typename T, std::size_t N>
auto make_array_from_vector(const std::vector<T>& vec,
                            const std::array<std::size_t, N>& indices) {
  // Use an index sequence to expand the indices array
  return make_array_from_vector_impl(vec, indices,
                                     std::make_index_sequence<N>{});
}

TEST(SparsePolynomial, SparsePolynomial1) {
  constexpr std::size_t dim = 3;

  const std::size_t deg = 5;
  const std::size_t deg1 = deg + 1;
  using NdPolynomial = SparsePolynomial<dim, std::size_t, mpq_class, false>;

  const std::size_t size_nd = vmath::pow(deg1, dim);

  const auto legendre = buildLegendrePolynomials<mpq_class>(deg);
  std::vector<NdPolynomial> basis_funcs;

  // loop on each element of the cartesian product of 1d polynomials
  for (std::size_t i = 0; i < size_nd; ++i) {
    // get the list of indices, this is like writing `i` in radix `deg1`
    std::array<std::size_t, dim> idxs;
    std::size_t idx = i;
    for (std::size_t d = 0; d < dim; ++d) {
      idxs[d] = idx % deg1;
      idx /= deg1;
    }

    // if the product belongs to \mathbb{P}^deg
    if (std::accumulate(idxs.begin(), idxs.end(), 0ULL) < deg1) {
      // add the cartesian product of elements indicated by `idxs`
      basis_funcs.emplace_back(
          make_array_from_vector<Polynomial<mpq_class>, dim>(legendre, idxs));
    }
  }

  for (std::size_t i = 0; i < basis_funcs.size(); ++i) {
    for (std::size_t j = 0; j < basis_funcs.size(); ++j) {
      const NdPolynomial phiiphij = basis_funcs[i] * basis_funcs[j];
      std::cout << "phiiphij: " << i << " " << j << std::endl;
      std::cout << phiiphij << std::endl;
    }
  }
}

// TODO: both scaled and not scaled versions
TEST(SparsePolynomial, Evaluate2D) {
  constexpr std::size_t Dim = 2;
  const Polynomial<double> xx({7, 1, 0});
  const Polynomial<double> yy({2, 0, 3, 1});
  const SparsePolynomial<Dim, std::size_t, double, false> poly({&xx, &yy});

  for (const auto& pt :
       {Eigen::Vector2d{0.1, 0.9}, Eigen::Vector2d{0.7, 0.6},
        Eigen::Vector2d{2.1, 3.2}, Eigen::Vector2d{17., 1.2}}) {
    EXPECT_DOUBLE_EQ(poly.evaluate(pt),
                     xx.evaluate(pt[0]) * yy.evaluate(pt[1]));
  }
}

TEST(SparsePolynomial, Evaluate3D) {
  constexpr std::size_t Dim = 3;
  const Polynomial<double> xx({7, 1, 0});
  const Polynomial<double> yy({2, 0, 3, 1});
  const Polynomial<double> zz({5, 2, 1});
  const SparsePolynomial<Dim, std::size_t, double, false> poly({&xx, &yy, &zz});

  for (const auto& pt :
       {Eigen::Vector3d{0.1, 0.9, 0.2}, Eigen::Vector3d{0.7, 0.6, 1.3},
        Eigen::Vector3d{2.1, 3.2, 4.4}, Eigen::Vector3d{17., 1.2, 5.3}}) {
    EXPECT_DOUBLE_EQ(
        poly.evaluate(pt),
        xx.evaluate(pt[0]) * yy.evaluate(pt[1]) * zz.evaluate(pt[2]));
  }
}

TEST(SparsePolynomial, Derivative) {
  //
}

TEST(SparsePolynomial, Gradient) {
  //
}

TEST(SparsePolynomial, SumOperator) {
  //
}

TEST(SparsePolynomial, MultOperator) {
  //
}

}  // namespace polynomial
}  // namespace vulpes
