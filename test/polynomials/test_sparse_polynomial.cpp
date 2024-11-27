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

#include "vulpes/polynomials/sparse_polynomial.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"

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

TEST(PolynomialTest, SparsePolynomial) {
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
}  // namespace polynomial
}  // namespace vulpes
