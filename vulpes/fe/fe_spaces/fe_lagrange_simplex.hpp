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

#ifndef VULPES_FE_FE_SPACES_HPP_
#define VULPES_FE_FE_SPACES_HPP_

#include <cstddef>

#include "vulpes/fe/fe_space.hpp"

namespace vulpes {
namespace fe {

using real_t = mpf_class;

namespace internal {
template <std::size_t Dim>
std::vector<Point<mpq_class, Dim>> computeLinspace(std::size_t n_pts) {
  const auto n_pts1 = mpq_class(n_pts - 1);
  std::vector<Point<mpq_class, Dim>> linspace;
  for (std::size_t j = 0; j < vmath::pow(n_pts, Dim); ++j) {
    Point<mpq_class, Dim> pt;
    std::size_t idx = j;
    std::size_t idx_sum = 0;
    for (std::size_t d = 0; d < Dim; ++d) {
      const auto idx_d = idx % n_pts;
      idx_sum += idx_d;
      pt[d] = mpq_class(idx_d) / n_pts1;
      idx /= n_pts;
    }
    if (idx_sum > (n_pts - 1)) {
      continue;
    }
    linspace.push_back(pt);
  }
  return linspace;
}
}  // namespace internal

template <std::size_t Dim, typename DofPolicy>
class FeSpaceLagrangeP : public FeSpaceBase<Dim, real_t, DofPolicy,
                                            FeSpaceLagrangeP<Dim, DofPolicy>> {
 public:
  FeSpaceLagrangeP(std::size_t order)
      : FeSpaceBase<Dim, real_t, DofPolicy, FeSpaceLagrangeP<Dim, DofPolicy>>(
            order) {
    const auto linspace = internal::computeLinspace<Dim>(order + 1);
    const auto coef = internal::computeLagrangianPolyCoef<mpq_class, Dim>(linspace);
  }

 protected:
  std::vector<Eigen::Matrix<real_t, -1, -1>> m_polys;
};

template <std::size_t Dim>
using FeSpaceLagrangeCP = FeSpaceLagrangeP<Dim, DofPolicyFeSpaceCP<Dim>>;

template <std::size_t Dim>
using FeSpaceLagrangeDP = FeSpaceLagrangeP<Dim, DofPolicyFeSpaceDP<Dim>>;

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_HPP_
