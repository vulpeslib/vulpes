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

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/polynomials/sparse_polynomial.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim, typename DofPolicy>
class FeSpaceModalQ : public FeSpaceBase<Dim, internal::real_t, DofPolicy,
                                         FeSpaceModalQ<Dim, DofPolicy>> {
 public:
  using Polynomial =
      polynomial::SparsePolynomial<Dim, std::size_t, internal::real_t, false>;
  FeSpaceModalQ(std::size_t order)
      : FeSpaceBase<Dim, internal::real_t, DofPolicy,
                    FeSpaceModalQ<Dim, DofPolicy>>(order) {
    using Polynomial1D = polynomial::Polynomial<internal::real_t>;

    const auto size = order + 1;
    const auto size_nd = vmath::pow(size, Dim);

    const auto legendre_q = polynomial::buildLegendrePolynomials<mpq_class>(order);
    // pass from exact representation to approximate one
    std::vector<Polynomial1D> legendre(legendre_q.size());
    std::transform(legendre_q.begin(), legendre_q.end(), legendre.begin(),
                   [](const auto& p) { return p.template to<internal::real_t>(); });

    // loop on each element of the cartesian product of 1d polynomials
    for (std::size_t i = 0; i < size_nd; ++i) {
      // get the list of indices, this is like writing `i` in radix `desizeg1`
      std::array<std::size_t, Dim> idxs;
      std::size_t idx = i;
      for (std::size_t d = 0; d < Dim; ++d) {
        idxs[d] = idx % size;
        idx /= size;
      }
      // if the product belongs to \mathbb{P}^deg
      if (std::accumulate(idxs.begin(), idxs.end(), 0ULL) < size) {
        std::array<const Polynomial1D*, Dim> comps_1d;
        // this should have exact double representation
        internal::real_t normalization = 1.0 / vmath::pow(2.0, Dim);
        for (std::size_t d = 0; d < Dim; ++d) {
          comps_1d[d] = &legendre[idxs[d]];
          normalization *= internal::real_t(2 * idxs[d] + 1);
        }
        // add the cartesian product of elements indicated by `idxs`
        m_polys.emplace_back(comps_1d);
        m_polys.back() *= internal::real_t(::sqrt(normalization));
      }
    }
  }

  const auto& getBasis() const { return m_polys; }

 protected:
  std::vector<Polynomial> m_polys;
};

template <std::size_t Dim>
using FeSpaceModalLegendreDQ = FeSpaceModalQ<Dim, DofPolicyFeSpaceDQ<Dim>>;

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_
