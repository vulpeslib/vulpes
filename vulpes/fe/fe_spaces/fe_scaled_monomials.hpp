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

#include "vulpes/fe/fe_space.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim, typename DofPolicy>
class FeSpaceScaledMonomials : public FeSpaceBase<
                                   Dim,
                                   internal::real_t,
                                   DofPolicy,
                                   FeSpaceScaledMonomials<Dim, DofPolicy>> {
 public:
  explicit FeSpaceScaledMonomials(std::size_t order)
      : FeSpaceBase<
            Dim,
            internal::real_t,
            DofPolicy,
            FeSpaceScaledMonomials<Dim, DofPolicy>>(order) {}

  inline static constexpr FeType elemType() {  //
    return FeType::Poly;
  };
};

template <std::size_t Dim>
using FeSpaceScaledMonomialsVEM =
    FeSpaceScaledMonomials<Dim, DofPolicyFeSpaceVEM<Dim>>;
}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_SCALED_MONOMIALS_HPP_
