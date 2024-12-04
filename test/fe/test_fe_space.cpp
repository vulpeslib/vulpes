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

template <typename FeSpaceType>
class FeSpaceTest : public ::testing::Test {};

using Dimensions = ::testing::Types<
    FeSpaceLagrangeCP<1>, FeSpaceSpectralCP<1>, FeSpaceLagrangeCQ<1>,
    FeSpaceSpectralCQ<1>, FeSpaceLagrangeCP<2>, FeSpaceSpectralCP<2>,
    FeSpaceLagrangeCQ<2>, FeSpaceSpectralCQ<2>, FeSpaceLagrangeCP<3>,
    FeSpaceSpectralCP<3>, FeSpaceLagrangeCQ<3>, FeSpaceSpectralCQ<3> >;
TYPED_TEST_SUITE(FeSpaceTest, Dimensions);

TYPED_TEST(FeSpaceTest, CheckBasisIsInterpolatory) {
  using FeSpace = TypeParam;
  constexpr std::size_t dim = FeSpace::dim;
  constexpr std::size_t max_k = 16 - (dim - 1) * 5;

  for (std::size_t k = 1; k < max_k; ++k) {
    FeSpace fe_space(k);
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j < k; ++j) {
        const auto& node = fe_space.getNodes()[i];
        const auto& basis_func = fe_space.getBasis()[j];
        const auto val = basis_func.evaluate(node);
        if (i == j) {
          EXPECT_LT(vmath::abs(mpf_class(val - 1.0)), 1e-32);
          EXPECT_DOUBLE_EQ(val.get_d(), 1.0);
        } else {
          EXPECT_LT(vmath::abs(val), 1e-32);
          EXPECT_NEAR(val.get_d(), 0.0, 1e-17);
        }
      }
    }
  }
}

TEST(FeSpaceSimplex, CheckNodes) {
  FeSpaceLagrangeCP<2> fe_space(3);
  const auto& nodes = fe_space.getNodes();
  using Point = std::decay_t<decltype(nodes[0])>;
  EXPECT_TRUE((nodes[0] - Point{0., 0.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[1] - Point{1 / 3., 0}).norm() < 1e-15);
  EXPECT_TRUE((nodes[2] - Point{2 / 3., 0}).norm() < 1e-15);
  EXPECT_TRUE((nodes[3] - Point{1, 0}).norm() < 1e-15);
  EXPECT_TRUE((nodes[4] - Point{0, 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[5] - Point{1 / 3., 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[6] - Point{2 / 3., 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[7] - Point{0, 2 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[8] - Point{1 / 3., 2 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[9] - Point{0, 1}).norm() < 1e-15);
}

TEST(FeSpaceTensor, CheckNodes) {
  FeSpaceLagrangeCQ<2> fe_space(3);
  const auto& nodes = fe_space.getNodes();
  using Point = std::decay_t<decltype(nodes[0])>;
  EXPECT_TRUE((nodes[0] - Point{0., 0.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[1] - Point{1 / 3., 0}).norm() < 1e-15);
  EXPECT_TRUE((nodes[2] - Point{2 / 3., 0}).norm() < 1e-15);
  EXPECT_TRUE((nodes[3] - Point{1, 0}).norm() < 1e-15);
  EXPECT_TRUE((nodes[4] - Point{0, 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[5] - Point{1 / 3., 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[6] - Point{2 / 3., 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[7] - Point{1, 1 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[8] - Point{0, 2 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[9] - Point{1 / 3., 2 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[10] - Point{2 / 3., 2 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[11] - Point{1, 2 / 3.}).norm() < 1e-15);
  EXPECT_TRUE((nodes[12] - Point{0, 1}).norm() < 1e-15);
  EXPECT_TRUE((nodes[13] - Point{1 / 3., 1}).norm() < 1e-15);
  EXPECT_TRUE((nodes[14] - Point{2 / 3., 1}).norm() < 1e-15);
  EXPECT_TRUE((nodes[15] - Point{1, 1}).norm() < 1e-15);
}

TEST(FeSpaceSpectralCP, CheckValueAtNodes1D) {
  {
    FeSpaceSpectralCP<1> fe_space1(1);
    const auto& nodes = fe_space1.getNodes();
    EXPECT_NEAR(nodes[0][0].get_d(), -1., 1e-14);
    EXPECT_NEAR(nodes[1][0].get_d(), 1., 1e-14);
  }
  {
    FeSpaceSpectralCP<1> fe_space2(2);
    const auto& nodes = fe_space2.getNodes();
    EXPECT_NEAR(nodes[0][0].get_d(), -1., 1e-14);
    EXPECT_NEAR(nodes[1][0].get_d(), 0., 1e-14);
    EXPECT_NEAR(nodes[2][0].get_d(), 1., 1e-14);
  }
  {
    FeSpaceSpectralCP<1> fe_space3(3);
    const auto& nodes = fe_space3.getNodes();
    EXPECT_NEAR(nodes[0][0].get_d(), -1., 1e-14);
    EXPECT_NEAR(nodes[1][0].get_d(), -0.4472135954999579, 1e-14);
    EXPECT_NEAR(nodes[2][0].get_d(), 0.4472135954999579, 1e-14);
    EXPECT_NEAR(nodes[3][0].get_d(), 1., 1e-14);
  }
  {
    FeSpaceSpectralCP<1> fe_space4(4);
    const auto& nodes = fe_space4.getNodes();
    EXPECT_NEAR(nodes[0][0].get_d(), -1., 1e-14);
    EXPECT_NEAR(nodes[1][0].get_d(), -6.546536707079772e-01, 1e-14);
    EXPECT_NEAR(nodes[2][0].get_d(), 0, 1e-14);
    EXPECT_NEAR(nodes[3][0].get_d(), 6.546536707079772e-01, 1e-14);
    EXPECT_NEAR(nodes[4][0].get_d(), 1., 1e-14);
  }
}

TEST(FeSpaceSpectralCP, CheckValueAtNodes2D) {
  // values taken from Hestaven-Warburton Matlab code
  {
    FeSpaceSpectralCP<2> fe_space(2);
    const auto& nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE((nodes[0] - Point{0.0e+00, 0.0e+00}).norm() < 1e-15);
    EXPECT_TRUE((nodes[1] - Point{5.0e-01, 0.0e+00}).norm() < 1e-15);
    EXPECT_TRUE((nodes[2] - Point{1.0e+00, 0.0e+00}).norm() < 1e-15);
    EXPECT_TRUE((nodes[3] - Point{0.0e+00, 5.0e-01}).norm() < 1e-15);
    EXPECT_TRUE((nodes[4] - Point{5.0e-01, 5.0e-01}).norm() < 1e-15);
    EXPECT_TRUE((nodes[5] - Point{0.0e+00, 1.0e+00}).norm() < 1e-15);
  }
  {
    FeSpaceSpectralCP<2> fe_space(3);
    const auto& nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE(
        (nodes[0] - Point{0.00000000000000000e+00, 0.00000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[1] - Point{2.76393202250020953e-01, 0.00000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[2] - Point{7.23606797749979047e-01, 0.00000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[3] - Point{1.00000000000000000e+00, 0.00000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[4] - Point{0.00000000000000000e+00, 2.76393202250020953e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[5] - Point{3.33333333333333259e-01, 3.33333333333333259e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[6] - Point{7.23606797749978936e-01, 2.76393202250021064e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[7] - Point{5.55111512312578270e-17, 7.23606797749978825e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[8] - Point{2.76393202250021064e-01, 7.23606797749978936e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[9] - Point{0.00000000000000000e+00, 1.00000000000000000e+00})
            .norm() < 1e-15);
  }
  {
    FeSpaceSpectralCP<2> fe_space(5);
    const auto& nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE(
        (nodes[0] - Point{0.0000000000000000e+00, 0.0000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[1] - Point{1.1747233803526752e-01, 5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[2] - Point{3.5738424175967742e-01, 0.0000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[3] - Point{6.4261575824032258e-01, 0.0000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[4] - Point{8.8252766196473231e-01, 0.0000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[5] - Point{1.0000000000000000e+00, 0.0000000000000000e+00})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[6] - Point{0.0000000000000000e+00, 1.1747233803526769e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[7] - Point{1.5776374274904559e-01, 1.5776374274904570e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[8] - Point{4.1437726133396274e-01, 1.7124547733207451e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[9] - Point{6.8447251450190860e-01, 1.5776374274904564e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[10] - Point{8.8252766196473242e-01, 1.1747233803526758e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[11] - Point{0.0000000000000000e+00, 3.5738424175967742e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[12] - Point{1.7124547733207457e-01, 4.1437726133396280e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[13] - Point{4.1437726133396274e-01, 4.1437726133396280e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[14] - Point{6.4261575824032258e-01, 3.5738424175967742e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[15] - Point{0.0000000000000000e+00, 6.4261575824032258e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[16] - Point{1.5776374274904581e-01, 6.8447251450190849e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[17] - Point{3.5738424175967742e-01, 6.4261575824032258e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[18] - Point{5.5511151231257827e-17, 8.8252766196473242e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[19] - Point{1.1747233803526769e-01, 8.8252766196473242e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[20] - Point{0.0000000000000000e+00, 1.0000000000000000e+00})
            .norm() < 1e-15);
  }
}

TEST(FeSpaceSpectralCP, CheckValueAtNodes3D) {
  // values taken from Hestaven-Warburton Matlab code
  {
    FeSpaceSpectralCP<3> fe_space(1);
    const auto nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE((nodes[0] - Point{0.0e+0, 0.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[1] - Point{1.0e+0, 0.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[2] - Point{0.0e+0, 1.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[3] - Point{0.0e+0, 0.0e+0, 1.0e+0}).norm() < 1e-15);
  }
  {
    FeSpaceSpectralCP<3> fe_space(2);
    const auto nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE((nodes[0] - Point{0.0e+0, 0.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[1] - Point{0.5e+0, 0.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[2] - Point{1.0e+0, 0.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[3] - Point{0.0e+0, 0.5e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[4] - Point{0.5e+0, 0.5e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[5] - Point{0.0e+0, 1.0e+0, 0.0e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[6] - Point{0.0e+0, 0.0e+0, 0.5e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[7] - Point{0.5e+0, 0.0e+0, 0.5e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[8] - Point{0.0e+0, 0.5e+0, 0.5e+0}).norm() < 1e-15);
    EXPECT_TRUE((nodes[9] - Point{0.0e+0, 0.0e+0, 1.0e+0}).norm() < 1e-15);
  }
  {
    FeSpaceSpectralCP<3> fe_space(3);
    const auto nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE(
        (nodes[0] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[1] - Point{2.7639320225002095e-01, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[2] - Point{7.2360679774997894e-01, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[3] - Point{1.0000000000000000e+00, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[4] - Point{0.0000000000000000e+00, 2.7639320225002101e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[5] - Point{3.3333333333333337e-01, 3.3333333333333331e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[6] - Point{7.2360679774997883e-01, 2.7639320225002101e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[7] - Point{0.0000000000000000e+00, 7.2360679774997894e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[8] - Point{2.7639320225002101e-01, 7.2360679774997894e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[9] - Point{0.0000000000000000e+00, 1.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[10] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                           2.7639320225002095e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[11] - Point{3.3333333333333326e-01, 5.5511151231257827e-17,
                           3.3333333333333337e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[12] - Point{7.2360679774997894e-01, 0.0000000000000000e+00,
                           2.7639320225002101e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[13] - Point{0.0000000000000000e+00, 3.3333333333333331e-01,
                           3.3333333333333337e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[14] - Point{3.3333333333333326e-01, 3.3333333333333331e-01,
                           3.3333333333333337e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[15] - Point{0.0000000000000000e+00, 7.2360679774997894e-01,
                           2.7639320225002106e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[16] - Point{0.0000000000000000e+00, 5.5511151231257827e-17,
                           7.2360679774997883e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[17] - Point{2.7639320225002095e-01, 1.1102230246251565e-16,
                           7.2360679774997894e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[18] - Point{0.0000000000000000e+00, 2.7639320225002101e-01,
                           7.2360679774997894e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[19] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                           1.0000000000000000e+00})
            .norm() < 1e-15);
  }
  {
    FeSpaceSpectralCP<3> fe_space(4);
    const auto nodes = fe_space.getNodes();
    using Point = std::decay_t<decltype(nodes[0])>;
    EXPECT_TRUE(
        (nodes[0] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[1] - Point{1.7267316464601135e-01, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[2] - Point{5.0000000000000000e-01, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[3] - Point{8.2732683535398854e-01, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[4] - Point{1.0000000000000000e+00, 0.0000000000000000e+00,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[5] - Point{0.0000000000000000e+00, 1.7267316464601129e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[6] - Point{2.2420821395450319e-01, 2.2420821395450319e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[7] - Point{5.5158357209099351e-01, 2.2420821395450319e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[8] - Point{8.2732683535398865e-01, 1.7267316464601129e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[9] - Point{0.0000000000000000e+00, 4.9999999999999994e-01,
                          5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[10] - Point{2.2420821395450324e-01, 5.5158357209099351e-01,
                           5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[11] - Point{5.0000000000000000e-01, 4.9999999999999994e-01,
                           5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[12] - Point{0.0000000000000000e+00, 8.2732683535398865e-01,
                           5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[13] - Point{1.7267316464601135e-01, 8.2732683535398865e-01,
                           5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[14] - Point{0.0000000000000000e+00, 1.0000000000000000e+00,
                           5.5511151231257827e-17})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[15] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                           1.7267316464601146e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[16] - Point{2.2420821395450319e-01, 0.0000000000000000e+00,
                           2.2420821395450330e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[17] - Point{5.5158357209099351e-01, 0.0000000000000000e+00,
                           2.2420821395450324e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[18] - Point{8.2732683535398865e-01, 0.0000000000000000e+00,
                           1.7267316464601146e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[19] - Point{0.0000000000000000e+00, 2.2420821395450324e-01,
                           2.2420821395450330e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[20] - Point{2.5000000000000000e-01, 2.5000000000000000e-01,
                           2.5000000000000000e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[21] - Point{5.5158357209099351e-01, 2.2420821395450324e-01,
                           2.2420821395450330e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[22] - Point{5.5511151231257827e-17, 5.5158357209099351e-01,
                           2.2420821395450324e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[23] - Point{2.2420821395450324e-01, 5.5158357209099351e-01,
                           2.2420821395450324e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[24] - Point{0.0000000000000000e+00, 8.2732683535398865e-01,
                           1.7267316464601140e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[25] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                           5.0000000000000000e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[26] - Point{2.2420821395450319e-01, 0.0000000000000000e+00,
                           5.5158357209099351e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[27] - Point{5.0000000000000000e-01, 0.0000000000000000e+00,
                           5.0000000000000000e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[28] - Point{0.0000000000000000e+00, 2.2420821395450330e-01,
                           5.5158357209099351e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[29] - Point{2.2420821395450319e-01, 2.2420821395450330e-01,
                           5.5158357209099351e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[30] - Point{0.0000000000000000e+00, 5.0000000000000000e-01,
                           5.0000000000000000e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[31] - Point{0.0000000000000000e+00, 5.5511151231257827e-17,
                           8.2732683535398865e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[32] - Point{1.7267316464601135e-01, 5.5511151231257827e-17,
                           8.2732683535398865e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[33] - Point{0.0000000000000000e+00, 1.7267316464601140e-01,
                           8.2732683535398865e-01})
            .norm() < 1e-15);
    EXPECT_TRUE(
        (nodes[34] - Point{0.0000000000000000e+00, 0.0000000000000000e+00,
                           1.0000000000000000e+00})
            .norm() < 1e-15);
  }
}

TEST(FeSpaceModal, CheckValueAtNodes2D) {
  FeSpaceModalLegendreDQ<2> fe_space(3);
  const auto& basis = fe_space.getBasis();
  EXPECT_NEAR(basis[0].evaluate({0.1, 0.1}).get_d(), 0.5, 1e-15);
  EXPECT_NEAR(basis[0].evaluate({0.1, 0.9}).get_d(), 0.5, 1e-15);
  EXPECT_NEAR(basis[0].evaluate({0.9, 0.1}).get_d(), 0.5, 1e-15);
  EXPECT_NEAR(basis[0].evaluate({0.9, 0.9}).get_d(), 0.5, 1e-15);
  //
  EXPECT_NEAR(basis[1].evaluate({0.1, 0.1}).get_d(), 8.6602540378443865e-02, 1e-15);
  EXPECT_NEAR(basis[1].evaluate({0.1, 0.9}).get_d(), 8.6602540378443865e-02, 1e-15);
  EXPECT_NEAR(basis[1].evaluate({0.9, 0.1}).get_d(), 7.7942286340599476e-01, 1e-15);
  EXPECT_NEAR(basis[1].evaluate({0.9, 0.9}).get_d(), 7.7942286340599476e-01, 1e-15);
  //
  EXPECT_NEAR(basis[2].evaluate({0.1, 0.1}).get_d(), 8.6602540378443865e-02, 1e-15);
  EXPECT_NEAR(basis[2].evaluate({0.1, 0.9}).get_d(), 7.7942286340599476e-01, 1e-15);
  EXPECT_NEAR(basis[2].evaluate({0.9, 0.1}).get_d(), 8.6602540378443865e-02, 1e-15);
  EXPECT_NEAR(basis[2].evaluate({0.9, 0.9}).get_d(), 7.7942286340599476e-01, 1e-15);
  //
  EXPECT_NEAR(basis[3].evaluate({0.1, 0.1}).get_d(), -5.4224648454369906e-01, 1e-15);
  EXPECT_NEAR(basis[3].evaluate({0.1, 0.9}).get_d(), -5.4224648454369906e-01, 1e-15);
  EXPECT_NEAR(basis[3].evaluate({0.9, 0.1}).get_d(), 7.9939430195617489e-01, 1e-15);
  EXPECT_NEAR(basis[3].evaluate({0.9, 0.9}).get_d(), 7.9939430195617489e-01, 1e-15);
  //
  EXPECT_NEAR(basis[4].evaluate({0.1, 0.1}).get_d(), 1.5000000000000003e-02, 1e-15);
  EXPECT_NEAR(basis[4].evaluate({0.1, 0.9}).get_d(), 1.3500000000000004e-01, 1e-15);
  EXPECT_NEAR(basis[4].evaluate({0.9, 0.1}).get_d(), 1.3500000000000001e-01, 1e-15);
  EXPECT_NEAR(basis[4].evaluate({0.9, 0.9}).get_d(), 1.2150000000000001e+00, 1e-15);
  //
  EXPECT_NEAR(basis[5].evaluate({0.1, 0.1}).get_d(), -5.4224648454369906e-01, 1e-15);
  EXPECT_NEAR(basis[5].evaluate({0.1, 0.9}).get_d(), 7.9939430195617489e-01, 1e-15);
  EXPECT_NEAR(basis[5].evaluate({0.9, 0.1}).get_d(), -5.4224648454369906e-01, 1e-15);
  EXPECT_NEAR(basis[5].evaluate({0.9, 0.9}).get_d(), 7.9939430195617489e-01, 1e-15);
}

}  // namespace fe

}  // namespace vulpes