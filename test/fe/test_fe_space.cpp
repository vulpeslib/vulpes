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

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_tensor.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {

namespace fe {

template <int N>
struct IntWrapper {
  inline static constexpr auto value = N;
};

// Test fixture for typed tests
template <typename DimWrapper>
class FeSpaceLagrangeCP_Test : public ::testing::Test {};

using Dimensions =
    ::testing::Types<IntWrapper<1>, IntWrapper<2>, IntWrapper<3>>;
TYPED_TEST_SUITE(FeSpaceLagrangeCP_Test, Dimensions);

TYPED_TEST(FeSpaceLagrangeCP_Test, CheckBasisIsInterpolatory) {
  constexpr std::size_t Dim = TypeParam::value;
  constexpr std::size_t max_k = 16 - (Dim - 1) * 4;

  for (std::size_t k = 1; k < max_k; ++k) {
    FeSpaceLagrangeCP<Dim> fe_space(k);
    std::cout << fe_space.getNodes().size() << std::endl;

    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        const auto& node = fe_space.getNodes()[i];
        const auto& basis_func = fe_space.getBasis()[j];
        const auto val = basis_func.evaluate(node);
        if (i == j) {
          EXPECT_LT(vmath::abs(mpf_class(val - 1.0)), vmath::epsilon(val));
          EXPECT_DOUBLE_EQ(val.get_d(), 1.0);
        } else {
          EXPECT_LT(vmath::abs(val), vmath::epsilon(val));
          EXPECT_NEAR(val.get_d(), 0.0, 1e-17);
        }
      }
    }
  }
}

TEST(FeSpaceSpectralCP, CheckLikeMatlab) {
  FeSpaceSpectralCP<1> fe_space1(3);
  FeSpaceSpectralCP<2> fe_space2(3);
  FeSpaceSpectralCP<3> fe_space3(3);
  //TODO
}

TEST(FeSpaceLagrangeCQ, CheckInterpolatory) {
  FeSpaceSpectralCQ<1> fe_space1(3);
  FeSpaceSpectralCQ<2> fe_space2(3);
  FeSpaceSpectralCQ<3> fe_space3(3);
  //TODO
}

TEST(FeSpaceModal, CheckLikeMatlab) {
  FeSpaceModalLegendreDQ<1> fe_space1(3);
  FeSpaceModalLegendreDQ<2> fe_space2(3);
  FeSpaceModalLegendreDQ<3> fe_space3(3);
  //TODO
}

}  // namespace fe

}  // namespace vulpes