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

#include <gmp.h>
#include <gmpxx.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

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
TEST(QRuleTest, GrundammMoellerBarycentric1D) {
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = mpfGrundammMoellerQuadrature<1>(1, precision);
    const auto& nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    EXPECT_TRUE(abs(mpf_class(nodes[0].weight - mpf_class("1"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("1/2"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/2"))) < eps);
  }
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = mpfGrundammMoellerQuadrature<1>(3, precision);
    const auto& nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    EXPECT_TRUE(abs(mpf_class(nodes[0].weight - mpq_class("2/3"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[1].weight - mpq_class("2/3"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[2].weight - mpq_class("-1/3"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("3/4"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/4"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[1].point[0] - mpq_class("1/4"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[1].point[1] - mpq_class("3/4"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[2].point[0] - mpq_class("1/2"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[2].point[1] - mpq_class("1/2"))) < eps);
  }
}

TEST(QRuleTest, GrundammMoellerBarycentric2D) {
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = mpfGrundammMoellerQuadrature<2>(1, precision);
    const auto& nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    EXPECT_TRUE(abs(mpf_class(nodes[0].weight - mpf_class("1"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("1/3"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/3"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[2] - mpq_class("1/3"))) < eps);
  }
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = mpfGrundammMoellerQuadrature<2>(3, precision);
    const auto& nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    using vmath::abs;
    EXPECT_TRUE(abs(mpf_class(nodes[0].weight - mpq_class("25/48"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[1].weight - mpq_class("25/48"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[2].weight - mpq_class("25/48"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[3].weight - mpq_class("-9/16"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("3/5"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/5"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[2] - mpq_class("1/5"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[1].point[0] - mpq_class("1/5"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[1].point[1] - mpq_class("3/5"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[1].point[2] - mpq_class("1/5"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[2].point[0] - mpq_class("1/5"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[2].point[1] - mpq_class("1/5"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[2].point[2] - mpq_class("3/5"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[3].point[0] - mpq_class("1/3"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[3].point[1] - mpq_class("1/3"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[3].point[2] - mpq_class("1/3"))) < eps);
  }
}

TEST(QRuleTest, GrundammMoellerBarycentric3D) {
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = mpfGrundammMoellerQuadrature<3>(1, precision);
    const auto& nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    using vmath::abs;
    EXPECT_TRUE(abs(mpf_class(nodes[0].weight - mpq_class("1"))) < eps);

    EXPECT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("1/4"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/4"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[2] - mpq_class("1/4"))) < eps);
    EXPECT_TRUE(abs(mpf_class(nodes[0].point[3] - mpq_class("1/4"))) < eps);
  }
}

TEST(QRuleTest, GrundammMoeller2DGMPTest) {
  constexpr std::size_t precision = 256;
  constexpr std::size_t max_deg = 24;
  mpf_set_default_prec(precision);
  const mpf_class eps = vmath::epsilon<mpf_class>();

  const auto integrals_ex = buildIntegrals2D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg; pdeg += 2) {
    const auto qrule_bary_mpf =
        mpfGrundammMoellerQuadrature<2>(pdeg, precision);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        mpf_class integral = 0.0;
        for (std::size_t q = 0; q < qrule_mpf.nodes.size(); ++q) {
          const mpf_class x = qrule_mpf.nodes[q].point[0];
          const mpf_class y = qrule_mpf.nodes[q].point[1];
          integral +=
              qrule_mpf.nodes[q].weight * vmath::upow(x, i) * vmath::upow(y, j);
        }
        const mpf_class err =
            vmath::abs(mpf_class(integral - integrals_ex[i][j]));
        EXPECT_TRUE(err < eps);
      }
    }
  }
}

TEST(QRuleTest, GrundammMoeller2DTest) {
  constexpr std::size_t precision = 256;
  constexpr std::size_t max_deg = 34;
  mpf_set_default_prec(precision);
  const mpf_class eps = vmath::epsilon<mpf_class>();

  const auto integrals_ex = buildIntegrals2D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg; pdeg += 2) {
    const auto qrule_bary_mpf =
        mpfGrundammMoellerQuadrature<2>(pdeg, precision);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        double integral = 0.0;
        for (std::size_t q = 0; q < qrule_mpf.nodes.size(); ++q) {
          const double x = qrule_d.nodes[q].point[0];
          const double y = qrule_d.nodes[q].point[1];
          integral +=
              qrule_d.nodes[q].weight * vmath::upow(x, i) * vmath::upow(y, j);
        }
        if (pdeg < 17) {
          EXPECT_NEAR(integral, integrals_ex[i][j].get_d(), 1e-13);
        }
        EXPECT_NEAR(integral, integrals_ex[i][j].get_d(), 1e-10);
      }
    }
  }
}

TEST(QRuleTest, GrundammMoeller3DGMPTest) {
  constexpr std::size_t precision = 256;
  constexpr std::size_t max_deg = 20;
  mpf_set_default_prec(precision);
  const mpf_class eps = vmath::epsilon<mpf_class>();

  const auto integrals_ex = buildIntegrals3D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg; pdeg += 2) {
    const auto qrule_bary_mpf =
        mpfGrundammMoellerQuadrature<3>(pdeg, precision);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        for (std::size_t k = 0; k < deg + 1; ++k) {
          if (i + j + k > deg) {
            continue;
          }
          mpf_class integral = 0.0;
          for (std::size_t q = 0; q < qrule_mpf.nodes.size(); ++q) {
            const mpf_class x = qrule_mpf.nodes[q].point[0];
            const mpf_class y = qrule_mpf.nodes[q].point[1];
            const mpf_class z = qrule_mpf.nodes[q].point[2];
            integral += qrule_mpf.nodes[q].weight * vmath::upow(x, i) *
                        vmath::upow(y, j) * vmath::upow(z, k);
          }

          const mpf_class err =
              vmath::abs(mpf_class(integral - integrals_ex[i][j][k]));
          EXPECT_TRUE(err < eps);
        }
      }
    }
  }
}

TEST(QRuleTest, GrundammMoeller3DTest) {
  constexpr std::size_t precision = 256;
  constexpr std::size_t max_deg = 34;
  mpf_set_default_prec(precision);
  const mpf_class eps = vmath::epsilon<mpf_class>();

  const auto integrals_ex = buildIntegrals3D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg; pdeg += 2) {
    const auto qrule_bary_mpf =
        mpfGrundammMoellerQuadrature<3>(pdeg, precision);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        for (std::size_t k = 0; k < deg + 1; ++k) {
          if (i + j + k > deg) {
            continue;
          }
          double integral = 0.0;
          for (std::size_t q = 0; q < qrule_mpf.nodes.size(); ++q) {
            const double x = qrule_d.nodes[q].point[0];
            const double y = qrule_d.nodes[q].point[1];
            const double z = qrule_d.nodes[q].point[2];
            integral += qrule_d.nodes[q].weight * vmath::upow(x, i) *
                        vmath::upow(y, j) * vmath::upow(z, k);
          }

          if (pdeg < 15) {
            EXPECT_NEAR(integral, integrals_ex[i][j][k].get_d(), 1e-13);
          }
          if (pdeg < 25) {
            EXPECT_NEAR(integral, integrals_ex[i][j][k].get_d(), 1e-11);
          }
          EXPECT_NEAR(integral, integrals_ex[i][j][k].get_d(), 1e-9);
        }
      }
    }
  }
}

TEST(QRuleTest, TabledTriangleTest) {
  constexpr std::size_t max_deg = 20;

  const auto integrals_ex = buildIntegrals2D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg + 1; pdeg++) {
    const auto qrule = castRule<double>(getTriangleTabledQuadrature(pdeg));
    const std::size_t deg = qrule.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        double integral = 0.0;
        for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
          const double x = qrule.nodes[q].point[0];
          const double y = qrule.nodes[q].point[1];
          integral +=
              qrule.nodes[q].weight * vmath::upow(x, i) * vmath::upow(y, j);
        }
        EXPECT_NEAR(integral, integrals_ex[i][j].get_d(), 1e-14);
      }
    }
  }
}

TEST(QRuleTest, TabledTetrahedronTest) {
  constexpr std::size_t max_deg = 20;

  const auto integrals_ex = buildIntegrals3D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg + 1; pdeg++) {
    const auto& qrule = castRule<double>(getTetrahedronTabledQuadrature(pdeg));
    const std::size_t deg = qrule.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        for (std::size_t k = 0; k < deg + 1; ++k) {
          if (i + j + k > deg) {
            continue;
          }
          double integral = 0.0;
          for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
            const double x = qrule.nodes[q].point[0];
            const double y = qrule.nodes[q].point[1];
            const double z = qrule.nodes[q].point[2];
            integral += qrule.nodes[q].weight * vmath::upow(x, i) *
                        vmath::upow(y, j) * vmath::upow(z, k);
          }
          EXPECT_NEAR(integral, integrals_ex[i][j][k].get_d(), 1e-14);
        }
      }
    }
  }
}
}  // namespace qrule
}  // namespace vulpes
