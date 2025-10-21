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

#ifndef VULPES_FE_FE_SPACES_FE_LAGRANGE_TENSOR_HPP_
#define VULPES_FE_FE_SPACES_FE_LAGRANGE_TENSOR_HPP_

#include <vector>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"

namespace vulpes {
namespace fe {

/**
 * @brief General finite element space on a tensor product cell with (nodal)
 * Lagrangian basis function, can be either continous or discontinuos.
 */
template <std::size_t Dim, typename DofPolicy, typename Poly1DPolicy>
class FeSpaceLagrangeQ : public FeSpaceBase<
                             Dim,
                             internal::real_t,
                             DofPolicy,
                             FeSpaceLagrangeQ<Dim, DofPolicy, Poly1DPolicy>> {
 public:
  using Polynomial = polynomial::NdPolynomial<internal::real_t, Dim, false>;
  explicit FeSpaceLagrangeQ(std::size_t order)
      : FeSpaceBase<
            Dim,
            internal::real_t,
            DofPolicy,
            FeSpaceLagrangeQ<Dim, DofPolicy, Poly1DPolicy>>(order) {
    const auto nodes_1d = Poly1DPolicy::computeNodes(order + 1);
    const auto coef_1d = internal::computeLagrangianPolyCoef<1>(nodes_1d);
    const auto size = order + 1;
    const auto size_nd = vmath::pow(size, Dim);
    m_nodes.resize(size_nd);
    // loop on each basis function, that is each element of the cartesian
    // product of 1d polynomials
    for (std::size_t i = 0; i < size_nd; ++i) {
      // this is like writing `i` in radix
      std::size_t idx = i;
      m_polys.emplace_back(size);
      std::fill(m_polys.back().data().begin(), m_polys.back().data().end(), 1);
      for (std::size_t d = 0; d < Dim; ++d) {
        const auto basis_id_cart_d = idx % size;
        const auto node_d = nodes_1d[basis_id_cart_d][0];
        idx /= size;
        // loop on each coef of the nd-polynomial
        for (std::size_t j = 0; j < size_nd; ++j) {
          std::array<std::size_t, Dim> coef_id_cart;
          std::size_t coef_id = j;
          for (std::size_t d2 = 0; d2 < Dim; ++d2) {
            coef_id_cart[d2] = coef_id % size;
            coef_id /= size;
          }
          // multiply by the 1d coef
          std::apply(
              [&](auto... args) {
                m_polys.back().coef(args...) *=
                    coef_1d(coef_id_cart[d], basis_id_cart_d);
              },
              coef_id_cart);
        }
        m_nodes[i][d] = node_d;
      }
    }
  }

  const auto& getNodes() const { return m_nodes; }
  const auto& getBasis() const { return m_polys; }
  inline static constexpr FeType elemType() {
    return FeType::Tensor;
  };

 protected:
  std::vector<Polynomial> m_polys;
  std::vector<Point<internal::real_t, Dim>> m_nodes;
};

/**
 * @brief Continuous lagrangian finite element space with equi-spaced nodes
 */
template <std::size_t Dim>
using FeSpaceLagrangeCQ = FeSpaceLagrangeQ<
    Dim,
    DofPolicyFeSpaceCQ<Dim>,
    internal::LagrangianNodesPolicy<1>>;

/**
 * @brief Discontinuous lagrangian finite element space with equi-spaced nodes
 */
template <std::size_t Dim>
using FeSpaceLagrangeDQ = FeSpaceLagrangeQ<
    Dim,
    DofPolicyFeSpaceDQ<Dim>,
    internal::LagrangianNodesPolicy<1>>;

/**
 * @brief Continuous spectral finite element space 
 */
template <std::size_t Dim>
using FeSpaceSpectralCQ = FeSpaceLagrangeQ<
    Dim,
    DofPolicyFeSpaceCQ<Dim>,
    internal::WarpAndBlendNodesPolicy<1>>;

/** 
 * @brief Discontinous spectral finite element space 
 */
template <std::size_t Dim>
using FeSpaceSpectralDQ = FeSpaceLagrangeQ<
    Dim,
    DofPolicyFeSpaceDQ<Dim>,
    internal::WarpAndBlendNodesPolicy<1>>;

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_LAGRANGE_TENSOR_HPP_
