// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_
#define VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_

#include <vector>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/geometry/mapping.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/polynomials/sparse_polynomial.hpp"

namespace vulpes {
namespace fe {

/**
 * @brief Modal FE Space on polytopal elements (tensor product of Legendre
 * polynomials on the bounding box). The total degree is limited to the given
 * order in the sum of the exponents.
 */
template <std::size_t Dim, typename DofPolicy, bool EnableScaling = false>
class FeSpaceModalQ : public FeSpaceBase<
                          Dim,
                          internal::real_t,
                          DofPolicy,
                          FeSpaceModalQ<Dim, DofPolicy, EnableScaling>> {
 public:
  inline static constexpr bool needBasisScaling() {
    return (Dim == 3 && EnableScaling);
  }
  // inline static constexpr bool needBasisScaling() { return false; }

  using Polynomial =
      polynomial::SparsePolynomial<Dim, uint8_t, internal::real_t, false>;
  using PolynomialFast =
      polynomial::SparsePolynomial<Dim, uint8_t, double, false>;
  explicit FeSpaceModalQ(std::size_t order)
      : FeSpaceBase<
            Dim,
            internal::real_t,
            DofPolicy,
            FeSpaceModalQ<Dim, DofPolicy, EnableScaling>>(order) {
    using Polynomial1D = polynomial::Polynomial<internal::real_t>;

    const auto n_basis_func = vmath::binomial(order + Dim, Dim);
    assert(
        (Dim == 1 && n_basis_func == (order + 1)) ||
        (Dim == 2 && n_basis_func == (order + 1) * (order + 2) / 2) ||
        (Dim == 3 &&
         n_basis_func == (order + 1) * (order + 2) * (order + 3) / 6));

    const auto legendre_q =
        polynomial::buildLegendrePolynomials<mpq_class>(order);
    // pass from exact representation to approximate one
    std::vector<Polynomial1D> legendre(legendre_q.size());
    std::transform(
        legendre_q.begin(), legendre_q.end(), legendre.begin(),
        [](const auto& p) { return p.template to<internal::real_t>(); });

    // loop on each element of the cartesian product of 1D polynomials
    // such that the sum of the 1D degrees is smaller than size
    for (std::size_t i = 0; i < n_basis_func; ++i) {
      const std::array<std::size_t, Dim> cart_idx =
          monomial::getMonomial<Dim, std::size_t>(i);
      std::array<const Polynomial1D*, Dim> comps_1d;
      // `1.0 / vmath::pow(2.0, Dim)` has exact double representation
      internal::real_t normalization = 1.0 / vmath::pow(2.0, Dim);
      for (std::size_t d = 0; d < Dim; ++d) {
        comps_1d[d] = &legendre[cart_idx[d]];
        normalization *= internal::real_t(2 * cart_idx[d] + 1);
      }
      // add the cartesian product of elements indicated by
      // the cartesian index `cart_idx`
      m_polys.emplace_back(comps_1d);
      if (Dim == 2) {
        // we match Lymph implementation but unit norm is not really needed
        // since it does not hold on the polygon but only on the bbox
        m_polys.back() *= internal::real_t(::sqrt(normalization));
      }
    }

    for (const auto& p : m_polys) {
      m_polys_fast.push_back(p.template to<double>());
    }
  }

  // constraint on cell shape (simplex, tensor, general)
  inline static constexpr FeType elemType() {  //
    return FeType::Poly;
  };

  template <typename CellType>
  inline static constexpr auto getMapping(const CellType& cell) {
    return geometry::CartesianMapping<double, Dim>{cell.bbox()};
  };

  inline static constexpr geometry::CellInitOptionsType cellInitOptions() {
    return geometry::CellInitFaces | geometry::CellInitBBox |
           geometry::CellInitNormals | geometry::CellInitMeasure |
           geometry::CellInitFaceDiameter | geometry::CellInitFaceKb |
           geometry::CellInitDiameter;
  };

  const auto& getBasis() const { return m_polys; }
  const auto& getBasisFast() const { return m_polys_fast; }

 protected:
  std::vector<Polynomial> m_polys;
  std::vector<PolynomialFast> m_polys_fast;
};

/**
 * @brief Modal Discontinuous Legendre FE Space on bounding box elements
 */
template <std::size_t Dim, bool EnableScaling = false>
using FeSpaceModalLegendreDQ =
    FeSpaceModalQ<Dim, DofPolicyFeSpaceDP<Dim>, EnableScaling>;

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_MODAL_TENSOR_HPP_
