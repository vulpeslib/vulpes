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
#include "vulpes/geometry/cell.hpp"
#include "vulpes/quadrature/qrule.hpp"

namespace vulpes {
namespace fe {

enum UpdateFlags {
  UpdateDefault = 0ULL,
  UpdateValues = 1ULL,
  UpdateGradients = (1ULL << 1ULL),
  UpdateHessians = (1ULL << 2ULL),
};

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

  template <typename FloatType, typename DofPolicy, typename FeSpace>
  void evalOnReferenceFrame(
      const FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace> &fe_space,
      const qrule::QuadratureRule<FloatType, Dim> &qrule) {
    // TODO
  }

  // TODO: index type should be template parameter
  void reinit(const geometry::Cell<Dim, real_t, int64_t> &cell,
              UpdateFlags flag) {
    // constexpr auto flag = expression.computeUpdateFlags();
    // compute jacobian and stuff
    // TODO
  }

 protected:
  const std::tuple<FeValuesScalar, FeValuesGrad> m_shapes;
};
}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_VALUES_HPP_
