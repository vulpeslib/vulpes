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

#ifndef VULPES_FE_FE_VALUES_HPP_
#define VULPES_FE_FE_VALUES_HPP_

#include <Eigen/Dense>
#include <cstddef>

#include "vulpes/fe/fe_space.hpp"

namespace vulpes {
namespace fe {

template <std::size_t Dim>
class FeValues {
 public:
  using real_t = double;
  using FeValuesScalar = Eigen::Matrix<real_t, -1, -1>;
  using FeValuesGrad = Eigen::Matrix<Eigen::Vector<real_t, Dim>, -1, -1>;

  template <ShapeKind ShapeKindVal>
  constexpr const auto &getShape() const {
    return std::get<ShapeKindVal>(m_shapes);
  }

  // void reinit(const Cell<Dim> &cell, expression) {
  //   constexpr auto flag = expression.computeUpdateFlags();
  //   // compute jacobian and stuff
  // }

 protected:
  std::tuple<FeValuesScalar, FeValuesGrad> m_shapes;
};
}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_VALUES_HPP_
