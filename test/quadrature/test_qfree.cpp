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

#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qfree {

using real_t = double;
using index_t = uint32_t;

namespace {
constexpr real_t area_ints_ex[6][6] = {
    {2.500000000000000e+00, -8.333333333333334e-01, 8.333333333333333e-01,
     -5.000000000000000e-01, 5.000000000000000e-01, -3.571428571428572e-01},
    {8.333333333333333e-01, -2.083333333333333e-01, 2.500000000000000e-01,
     -1.250000000000000e-01, 1.428571428571429e-01, -8.928571428571429e-02},
    {9.375000000000000e-01, -4.375000000000000e-01, 3.819444444444444e-01,
     -2.708333333333333e-01, 2.470238095238095e-01, -1.967592592592592e-01},
    {6.874999999999999e-01, -3.333333333333333e-01, 2.767857142857143e-01,
     -2.008928571428571e-01, 1.775793650793651e-01, -1.438492063492063e-01},
    {8.020833333333333e-01, -4.717261904761905e-01, 3.809523809523809e-01,
     -2.996031746031745e-01, 2.594246031746031e-01, -2.207341269841270e-01},
    {7.812500000000000e-01, -4.827008928571428e-01, 3.833912037037037e-01,
     -3.062375992063492e-01, 2.624684343434343e-01, -2.252529010341510e-01},
};

constexpr real_t edge_ints_ex1[6][6] = {
    {2.500000000000000e+00, 0, 8.333333333333334e-01, 0, 5.000000000000000e-01,
     0},
    {-6.250000000000000e-01, 6.250000000000000e-01, -2.083333333333334e-01,
     3.750000000000000e-01, -1.250000000000000e-01, 2.678571428571428e-01},
    {6.250000000000000e-01, -3.125000000000000e-01, 3.333333333333333e-01,
     -1.875000000000000e-01, 2.321428571428572e-01, -1.339285714285714e-01},
    {-3.906250000000000e-01, 3.281250000000000e-01, -2.239583333333333e-01,
     2.209821428571428e-01, -1.584821428571429e-01, 1.674107142857143e-01},
    {3.437500000000000e-01, -2.500000000000000e-01, 2.217261904761905e-01,
     -1.741071428571428e-01, 1.651785714285715e-01, -1.339285714285715e-01},
    {-2.734375000000000e-01, 2.287946428571428e-01, -1.860119047619048e-01,
     1.674107142857143e-01, -1.417410714285714e-01, 1.324066558441558e-01},
};
constexpr real_t edge_ints_ex2[6][6] = {
    {2.500000000000000e+00, -2.500000000000000e+00, 2.500000000000000e+00,
     -2.500000000000000e+00, 2.500000000000000e+00, -2.500000000000000e+00},
    {6.250000000000000e-01, -6.250000000000000e-01, 6.250000000000000e-01,
     -6.250000000000000e-01, 6.250000000000000e-01, -6.250000000000000e-01},
    {1.458333333333333e+00, -1.458333333333333e+00, 1.458333333333333e+00,
     -1.458333333333333e+00, 1.458333333333333e+00, -1.458333333333333e+00},
    {1.015625000000000e+00, -1.015625000000000e+00, 1.015625000000000e+00,
     -1.015625000000000e+00, 1.015625000000000e+00, -1.015625000000000e+00},
    {1.718750000000000e+00, -1.718750000000000e+00, 1.718750000000000e+00,
     -1.718750000000000e+00, 1.718750000000000e+00, -1.718750000000000e+00},
    {1.731770833333333e+00, -1.731770833333333e+00, 1.731770833333333e+00,
     -1.731770833333333e+00, 1.731770833333333e+00, -1.731770833333333e+00},
};
constexpr real_t edge_ints_ex3[6][6] = {
    {2.236067977499790e+00, 0, 7.453559924999299e-01, 0, 4.472135954999580e-01,
     0},
    {2.236067977499790e+00, -3.726779962499649e-01, 7.453559924999299e-01,
     -2.236067977499790e-01, 4.472135954999580e-01, -1.597191412499850e-01},
    {2.422406975624772e+00, -7.453559924999299e-01, 8.571593913749194e-01,
     -4.472135954999579e-01, 5.270731661249505e-01, -3.194382824999700e-01},
    {2.795084971874737e+00, -1.173935688187389e+00, 1.080766189124898e+00,
     -7.107501785624331e-01, 6.867923073749354e-01, -5.102139234374520e-01},
    {3.382052815968431e+00, -1.714318782749839e+00, 1.436141278406115e+00,
     -1.054146332249901e+00, 9.418992690936613e-01, -7.631025637499281e-01},
    {4.239212207343351e+00, -2.432389421952896e+00, 1.963214444531065e+00,
     -1.525095966796731e+00, 1.323450550968625e+00, -1.115513168970065e+00},
};

}  // namespace

TEST(QFreeTest, QFree2DSpaceQTest) {
  constexpr index_t max_deg = 6;
  constexpr real_t eps = 5e-16;

  geometry::Cell2D<real_t> cell;
  cell.vtxs.resize(2, 3);
  cell.vtxs << .5, -1, 1.5, 1, -1, -1;

  const auto [area_ints, edge_ints] =
      integrateMonomialsQuadratureFree2D<false>(cell, max_deg);

  for (uint32_t i = 0; i < max_deg; ++i) {
    for (uint32_t j = 0; j < max_deg; ++j) {
      EXPECT_NEAR(area_ints(i, j), area_ints_ex[i][j], eps);
      EXPECT_NEAR(edge_ints(i, j, 0), edge_ints_ex1[i][j], eps);
      EXPECT_NEAR(edge_ints(i, j, 1), edge_ints_ex2[i][j], eps);
      EXPECT_NEAR(edge_ints(i, j, 2), edge_ints_ex3[i][j], eps);
    }
  }
}

TEST(QFreeTest, QFree2DSpacePTest) {
  constexpr index_t max_deg = 6;
  constexpr real_t eps = 5e-16;

  geometry::Cell2D<real_t> cell;
  cell.vtxs.resize(2, 3);
  cell.vtxs << .5, -1, 1.5, 1, -1, -1;

  const auto [area_ints, edge_ints] =
      integrateMonomialsQuadratureFree2D<true>(cell, max_deg);

  for (uint32_t i = 0; i < max_deg; ++i) {
    for (uint32_t j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      EXPECT_NEAR(area_ints(i, j), area_ints_ex[i][j], eps);
      EXPECT_NEAR(edge_ints(i, j, 0), edge_ints_ex1[i][j], eps);
      EXPECT_NEAR(edge_ints(i, j, 1), edge_ints_ex2[i][j], eps);
      EXPECT_NEAR(edge_ints(i, j, 2), edge_ints_ex3[i][j], eps);
    }
  }
}

TEST(QFreeTest, QFree2DNonconvexTest) {
  constexpr index_t max_deg = 1;
  constexpr real_t eps = 3e-16;

  geometry::Cell2D<real_t> cell;
  cell.vtxs.resize(2, 8);
  // a "C" like shape translated by [10, 10]
  cell.vtxs << 10, 12, 12, 11, 11, 12, 12, 10, 10, 10, 11, 11, 12, 12, 13, 13;

  const auto [area_ints, edge_ints] =
      integrateMonomialsQuadratureFree2D<false>(cell, max_deg);
  EXPECT_NEAR(area_ints(0, 0), 5, eps);
  EXPECT_NEAR(area_ints(1, 0), 54.5, eps);
  EXPECT_NEAR(area_ints(0, 1), 57.5, eps);
  EXPECT_NEAR(area_ints(1, 1), 626.75, eps);

  EXPECT_NEAR(edge_ints(0, 0, 0), 2., eps);
  EXPECT_NEAR(edge_ints(1, 0, 0), 22., eps);
  EXPECT_NEAR(edge_ints(0, 1, 0), 20., eps);
  EXPECT_NEAR(edge_ints(1, 1, 0), 220., eps);

  EXPECT_NEAR(edge_ints(0, 0, 1), 1., eps);
  EXPECT_NEAR(edge_ints(1, 0, 1), 12., eps);
  EXPECT_NEAR(edge_ints(0, 1, 1), 10.5, eps);
  EXPECT_NEAR(edge_ints(1, 1, 1), 126., eps);

  EXPECT_NEAR(edge_ints(0, 0, 2), 1., eps);
  EXPECT_NEAR(edge_ints(1, 0, 2), 11.5, eps);
  EXPECT_NEAR(edge_ints(0, 1, 2), 11.0, eps);
  EXPECT_NEAR(edge_ints(1, 1, 2), 126.5, eps);

  EXPECT_NEAR(edge_ints(0, 0, 3), 1., eps);
  EXPECT_NEAR(edge_ints(1, 0, 3), 11.0, eps);
  EXPECT_NEAR(edge_ints(0, 1, 3), 11.5, eps);
  EXPECT_NEAR(edge_ints(1, 1, 3), 126.5, eps);

  EXPECT_NEAR(edge_ints(0, 0, 4), 1., eps);
  EXPECT_NEAR(edge_ints(1, 0, 4), 11.5, eps);
  EXPECT_NEAR(edge_ints(0, 1, 4), 12.0, eps);
  EXPECT_NEAR(edge_ints(1, 1, 4), 138., eps);

  EXPECT_NEAR(edge_ints(0, 0, 5), 1., eps);
  EXPECT_NEAR(edge_ints(1, 0, 5), 12., eps);
  EXPECT_NEAR(edge_ints(0, 1, 5), 12.5, eps);
  EXPECT_NEAR(edge_ints(1, 1, 5), 150., eps);

  EXPECT_NEAR(edge_ints(0, 0, 6), 2., eps);
  EXPECT_NEAR(edge_ints(1, 0, 6), 22., eps);
  EXPECT_NEAR(edge_ints(0, 1, 6), 26., eps);
  EXPECT_NEAR(edge_ints(1, 1, 6), 286., eps);

  EXPECT_NEAR(edge_ints(0, 0, 7), 3., eps);
  EXPECT_NEAR(edge_ints(1, 0, 7), 30., eps);
  EXPECT_NEAR(edge_ints(0, 1, 7), 34.5, eps);
  EXPECT_NEAR(edge_ints(1, 1, 7), 345., eps);
}

template <bool PPoly, bool Pruning>
struct OperatorQuadratureFree3D {
  static constexpr bool is_ppoly = PPoly;
  std::pair<VolumeIntegral3D<PPoly, real_t, index_t>,
            LowerIntegral3D<PPoly, real_t, index_t>>
  operator()(const geometry::Cell3D<real_t, index_t>& elem, index_t deg) const {
    return integrateMonomialsQuadratureFree3D<PPoly, Pruning, real_t, index_t>(
        elem, deg);
  }
};

template <typename T>
class QFreeTestOptioned3D : public testing::Test {
 public:
  using OptionedQuadratureFree3D = T;
};

using QuadratureFree3DInstances =
    ::testing::Types<OperatorQuadratureFree3D<false, false>,
                     OperatorQuadratureFree3D<false, true>,
                     OperatorQuadratureFree3D<true, false>,
                     OperatorQuadratureFree3D<true, true>>;
TYPED_TEST_SUITE(QFreeTestOptioned3D, QuadratureFree3DInstances);

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec) {
  os << "[";
  for (size_t i = 0; i < vec.size(); ++i) {
    os << vec[i];
    if (i != vec.size() - 1) {
      os << ", ";
    }
  }
  os << "]";
  return os;
}

TYPED_TEST(QFreeTestOptioned3D, QFree3DCube) {
  constexpr index_t max_deg = 4;

  // unit cube centered in [1, 1]
  const geometry::Cell3D<real_t, index_t> cell({{0, 2, 4, 1},
                                                {0, 3, 5, 2},
                                                {0, 1, 6, 3},
                                                {7, 5, 3, 6},
                                                {7, 4, 2, 5},
                                                {7, 6, 1, 4}},
                                               {{1.0, 1.0, 1.0},
                                                {2.0, 1.0, 1.0},
                                                {1.0, 2.0, 1.0},
                                                {1.0, 1.0, 2.0},
                                                {2.0, 2.0, 1.0},
                                                {1.0, 2.0, 2.0},
                                                {2.0, 1.0, 2.0},
                                                {2.0, 2.0, 2.0}});

  std::cout << cell.face_xF_idx << std::endl;
  std::cout << cell.edges_to_compute << std::endl;

  using OptionedQuadratureFree3D =
      typename TestFixture::OptionedQuadratureFree3D;
  const auto quadratureFree3D_instance = OptionedQuadratureFree3D();
  const auto [vol_ints, surf_ints] = quadratureFree3D_instance(cell, max_deg);
  for (index_t i = 0; i < max_deg; ++i) {
    for (index_t j = 0; j < max_deg; ++j) {
      for (index_t k = 0; k < max_deg; ++k) {
        if (OptionedQuadratureFree3D::is_ppoly && (i + j + k) > max_deg) {
          continue;
        }
        const real_t Ix = (vmath::upow(2.0, i + 1) - 1.0) / (i + 1);
        const real_t Iy = (vmath::upow(2.0, j + 1) - 1.0) / (j + 1);
        const real_t Iz = (vmath::upow(2.0, k + 1) - 1.0) / (k + 1);
        EXPECT_DOUBLE_EQ(vol_ints(i, j, k), Ix * Iy * Iz);

        EXPECT_DOUBLE_EQ(surf_ints(i, j, k, 0), Ix * Iy);
        EXPECT_DOUBLE_EQ(surf_ints(i, j, k, 1), Iy * Iz);
        EXPECT_DOUBLE_EQ(surf_ints(i, j, k, 2), Ix * Iz);
        EXPECT_DOUBLE_EQ(surf_ints(i, j, k, 3), Ix * Iy * vmath::upow(2.0, k));
        EXPECT_DOUBLE_EQ(surf_ints(i, j, k, 4), Ix * vmath::upow(2.0, j) * Iz);
        EXPECT_DOUBLE_EQ(surf_ints(i, j, k, 5), vmath::upow(2.0, i) * Iy * Iz);
      }
    }
  }
}

TYPED_TEST(QFreeTestOptioned3D, QFree3DConcave) {
  constexpr index_t max_deg = 4;

  // A "C" like volume made by the subtraction on a parallelepiped and a cube
  const geometry::Cell3D<real_t, index_t> cell(
      {
          {
              {0, 1, 2, 3, 4, 5, 6, 7},
              {15, 14, 13, 12, 11, 10, 9, 8},
              {0, 8, 9, 1},
              {8, 0, 7, 15},
              {15, 7, 6, 14},
              {5, 13, 14, 6},
              {12, 13, 5, 4},
              {11, 12, 4, 3},
              {10, 11, 3, 2},
              {9, 10, 2, 1},
          },
      },
      {{
          geometry::Point<double, 3>{0.5, 0.5, 0.3},
          geometry::Point<double, 3>{0.5, 3.5, 0.3},
          geometry::Point<double, 3>{2.5, 3.5, 0.3},
          geometry::Point<double, 3>{2.5, 2.5, 0.3},
          geometry::Point<double, 3>{1.5, 2.5, 0.3},
          geometry::Point<double, 3>{1.5, 1.5, 0.3},
          geometry::Point<double, 3>{2.5, 1.5, 0.3},
          geometry::Point<double, 3>{2.5, 0.5, 0.3},
          geometry::Point<double, 3>{0.5, 0.5, 1.3},
          geometry::Point<double, 3>{0.5, 3.5, 1.3},
          geometry::Point<double, 3>{2.5, 3.5, 1.3},
          geometry::Point<double, 3>{2.5, 2.5, 1.3},
          geometry::Point<double, 3>{1.5, 2.5, 1.3},
          geometry::Point<double, 3>{1.5, 1.5, 1.3},
          geometry::Point<double, 3>{2.5, 1.5, 1.3},
          geometry::Point<double, 3>{2.5, 0.5, 1.3},
      }});

  std::cout << cell.face_xF_idx << std::endl;
  std::cout << cell.edges_to_compute << std::endl;

  using OptionedQuadratureFree3D =
      typename TestFixture::OptionedQuadratureFree3D;
  const auto quadratureFree3D_instance = OptionedQuadratureFree3D();
  const auto [vol_ints, surf_ints] = quadratureFree3D_instance(cell, max_deg);
  for (index_t i = 0; i < max_deg; ++i) {
    for (index_t j = 0; j < max_deg; ++j) {
      for (index_t k = 0; k < max_deg; ++k) {
        if (OptionedQuadratureFree3D::is_ppoly && (i + j + k) > max_deg) {
          continue;
        }
        // compute the integrals as difference of two parallelepiped
        const real_t Ix_outer =
            (vmath::upow(2.5, i + 1) - vmath::upow(0.5, i + 1)) / (i + 1);
        const real_t Iy_outer =
            (vmath::upow(3.5, j + 1) - vmath::upow(0.5, j + 1)) / (j + 1);

        const real_t Ix_inner =
            (vmath::upow(2.5, i + 1) - vmath::upow(1.5, i + 1)) / (i + 1);
        const real_t Iy_inner =
            (vmath::upow(2.5, j + 1) - vmath::upow(1.5, j + 1)) / (j + 1);

        const real_t Iz =
            (vmath::upow(1.3, k + 1) - vmath::upow(0.3, k + 1)) / (k + 1);

        EXPECT_DOUBLE_EQ(vol_ints(i, j, k),
                         (Ix_outer * Iy_outer - Ix_inner * Iy_inner) * Iz);

        // check the face integrals on the concave faces
        EXPECT_DOUBLE_EQ(
            surf_ints(i, j, k, 0),
            (Ix_outer * Iy_outer - Ix_inner * Iy_inner) * vmath::upow(0.3, k));
        EXPECT_DOUBLE_EQ(
            surf_ints(i, j, k, 1),
            (Ix_outer * Iy_outer - Ix_inner * Iy_inner) * vmath::upow(1.3, k));
      }
    }
  }
}

namespace {
// integral of x^i y^j in triangle contained in [-1, 1]^2
std::vector<std::vector<mpq_class>> buildIntegrals2D(std::size_t deg) {
  std::vector<std::vector<mpq_class>> I;
  I.resize(deg + 1);
  for (auto& i : I) {
    i.resize(deg + 1);
  }

  I[0][0] = mpq_class(2, 1);

  for (std::size_t i = 0; i < deg + 1; ++i) {
    for (std::size_t j = 0; j < deg + 1; ++j) {
      if (i == 0 && j == 0) {
        continue;
      }
      // quadrature free rule: set origin x_F (-1, 1)
      // volume integral
      const mpq_class Ij = (j > 0) ? I[i][j - 1] : mpq_class(0);
      const mpq_class Ii = (i > 0) ? I[i - 1][j] : mpq_class(0);
      // boundary integral (only on bottom edge, others is zero due to distance
      // from origin (-1, 1))
      const mpq_class Ibdr =
          vmath::pow1(j) *
          (mpq_class(1, i + 1) + mpq_class(vmath::pow1(i), i + 1));
      I[i][j] = mpq_class(1, i + j + 2) * (2 * Ibdr - i * Ii + j * Ij);
    }
  }
  return I;
}

// integral of x^i y^j z^k in tetrahedron contained in [-1, 1]^3
std::vector<std::vector<std::vector<mpq_class>>> buildIntegrals3D(
    std::size_t deg) {
  std::vector<std::vector<std::vector<mpq_class>>> I;
  I.resize(deg + 1);
  for (auto& i : I) {
    i.resize(deg + 1, std::vector<mpq_class>(deg + 1, 0));
  }

  const auto I2D = buildIntegrals2D(deg);
  I[0][0][0] = mpq_class(4, 3);
  for (std::size_t i = 0; i < deg + 1; ++i) {
    for (std::size_t j = 0; j < deg + 1; ++j) {
      for (std::size_t k = 0; k < deg + 1; ++k) {
        if (i == 0 && j == 0 && k == 0) {
          continue;
        }
        // quadrature free rule: set origin x_F (-1, -1, 1)
        // volume integrals
        const mpq_class Ii = (i > 0) ? I[i - 1][j][k] : mpq_class(0);
        const mpq_class Ij = (j > 0) ? I[i][j - 1][k] : mpq_class(0);
        const mpq_class Ik = (k > 0) ? I[i][j][k - 1] : mpq_class(0);
        // boundary integral, face
        const mpq_class Ibdr = vmath::pow1(k) * I2D[i][j];
        I[i][j][k] =
            mpq_class(1, i + j + k + 3) * (2 * Ibdr - i * Ii - j * Ij + k * Ik);
      }
    }
  }

  return I;
}
}  // namespace

TYPED_TEST(QFreeTestOptioned3D, QFree3DTetrahedra) {
  constexpr index_t max_deg = 8;

  const geometry::Cell3D<real_t, index_t> cell(
      {
          {
              {0, 2, 1},
              {0, 1, 3},
              {0, 3, 2},
              {1, 2, 3},
          },
      },
      {{
          geometry::Point<double, 3>{-1.0, -1.0, -1.0},
          geometry::Point<double, 3>{1.0, -1.0, -1.0},
          geometry::Point<double, 3>{-1.0, 1.0, -1.0},
          geometry::Point<double, 3>{-1.0, -1.0, 1.0},
      }});

  std::cout << cell.face_xF_idx << std::endl;
  std::cout << cell.edges_to_compute << std::endl;

  const auto I = buildIntegrals3D(max_deg);
  const auto Iarea = buildIntegrals2D(max_deg);

  using OptionedQuadratureFree3D =
      typename TestFixture::OptionedQuadratureFree3D;
  const auto quadratureFree3D_instance = OptionedQuadratureFree3D();
  const auto [vol_ints, area_ints] = quadratureFree3D_instance(cell, max_deg);
  for (index_t i = 0; i < max_deg; ++i) {
    for (index_t j = 0; j < max_deg; ++j) {
      for (index_t k = 0; k < max_deg; ++k) {
        if (OptionedQuadratureFree3D::is_ppoly && (i + j + k) > max_deg) {
          continue;
        }
        EXPECT_NEAR(vol_ints(i, j, k), I[i][j][k].get_d(), 1e-15);
        EXPECT_NEAR(area_ints(i, j, k, 0), vmath::pow1(k) * Iarea[i][j].get_d(),
                    1e-15);
        EXPECT_NEAR(area_ints(i, j, k, 1), vmath::pow1(j) * Iarea[i][k].get_d(),
                    1e-15);
        EXPECT_NEAR(area_ints(i, j, k, 2), vmath::pow1(i) * Iarea[j][k].get_d(),
                    1e-15);
      }
    }
  }
}

TEST(QFreeTest, FrugalVandermondeDecomposition2D) {
  {
    const std::tuple[Q, R, pts] =
        internal::vandermondeDecomposition<double, 2>(1);
    Eigen::MatrixXd Qex(3, 3);
    Qex << -7.7459666924148318e-01, -6.3245553203367610e-01,
        -4.8909213260706887e-17, 4.4721359549995798e-01,
        -5.4772255750516619e-01, -7.0710678118654757e-01,
        4.4721359549995798e-01, -5.4772255750516607e-01, 7.0710678118654746e-01;
    Eigen::MatrixXd Rex(3, 3);
    Rex << -1.2909944487358056e+00, -2.5819888974716099e-01,
        -7.7459666924148318e-01, 0.0000000000000000e+00,
        -1.2649110640673518e+00, -6.3245553203367599e-01,
        0.0000000000000000e+00, 0.0000000000000000e+00, -8.1649658092772592e-01;
    Eigen::MatrixXd ptsex(2, 3);
    ptsex << -5.7735026918962573e-01, 5.7735026918962573e-01,
        5.7735026918962573e-01, -5.7735026918962573e-01, 5.7735026918962573e-01,
        -5.7735026918962573e-01;
    EXPECT_LT((Qex - Q).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((Rex - R).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((ptsex - pts).cwiseAbs().maxCoeff(), 1e-12);
  }
}

TEST(QFreeTest, FrugalQpts) {
  constexpr double PHI1 = .525731112119133606;
  constexpr double PHI2 = .850650808352039932;
  using Point = Eigen::Vector<double, 3>;
  std::vector<Point> ico_vtxs = {
      {-PHI1, 0.0, PHI2}, {PHI1, 0.0, PHI2},   {-PHI1, 0.0, -PHI2},
      {PHI1, 0.0, -PHI2}, {0.0, PHI2, PHI1},   {0.0, PHI2, -PHI1},
      {0.0, -PHI2, PHI1}, {0.0, -PHI2, -PHI1}, {PHI2, PHI1, 0.0},
      {-PHI2, PHI1, 0.0}, {PHI2, -PHI1, 0.0},  {-PHI2, -PHI1, 0.0}};
  for (auto& pt : ico_vtxs) {
    pt.array() += 0.5;
  }

  datastructure::CrsMapUncompressed<int32_t> ico_faces = {
      {0, 4, 1},  {0, 9, 4},  {9, 5, 4},  {4, 5, 8},  {4, 8, 1},
      {8, 10, 1}, {8, 3, 10}, {5, 3, 8},  {5, 2, 3},  {2, 7, 3},
      {7, 10, 3}, {7, 6, 10}, {7, 11, 6}, {11, 0, 6}, {0, 1, 6},
      {6, 1, 10}, {9, 0, 11}, {9, 11, 2}, {9, 2, 5},  {7, 2, 11}};
  geometry::Cell3D<double, int32_t> cell(ico_faces, ico_vtxs);

  const auto [vints, fints] = integrateMonomialsQuadratureFree3D<true, false>(cell, 10);
  datastructure::SimplexDataView<3, true, double, int32_t> vints_view(
      vints.begin(), vints.dim());
  const auto qrule = computeFrugalQuadrature<double, int32_t, 3>(vints_view);
}

}  // namespace qfree
}  // namespace vulpes
