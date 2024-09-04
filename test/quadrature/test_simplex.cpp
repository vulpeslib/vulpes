// ------------------------------------------------------------------------------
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
// ------------------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <cmath>

#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

namespace {
// integral of x^i y^j in triangle contained in [-1, 1]^2
std::vector<std::vector<mpq_class>> buildIntegrals2D(std::size_t deg) {
  std::vector<std::vector<mpq_class>> I;
  I.resize(deg + 1);
  for (auto &i : I) i.resize(deg + 1);

  I[0][0] = mpq_class(2, 1);

  for (size_t i = 0; i < deg; ++i) {
    for (size_t j = 0; j < deg; ++j) {
      if (i == 0 && j == 0) continue;
      // quadrature free rule:
      // volume integral
      mpq_class Ij = (j > 0) ? mpq_class(I[i][j - 1]) : mpq_class(0);
      mpq_class Ii = (i > 0) ? mpq_class(I[i - 1][j]) : mpq_class(0);
      // boundary integral (only on bottom edge, others is zero due to distance
      // from origin (-1, 1))
      mpq_class Ibdr =
          (1 - 2 * (int(j) % 2)) *
          (mpq_class(1, i + 1) + mpq_class(1 - 2 * (int(i) % 2), i + 1));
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
  for (auto &i : I) i.resize(deg + 1, std::vector<mpq_class>{deg + 1});


  return I;
}

}  // namespace
TEST(QRuleTest, GrundammMoellerBarycentric1D) {
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = buildGrundammMoeller<mpf_class, 1>(1);
    const auto &nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    ASSERT_TRUE(abs(mpf_class(nodes[0].weight - mpf_class("1"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("1/2"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/2"))) < eps);
  }
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = buildGrundammMoeller<mpf_class, 1>(3);
    const auto &nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    ASSERT_TRUE(abs(mpf_class(nodes[0].weight - mpq_class("2/3"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[1].weight - mpq_class("2/3"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[2].weight - mpq_class("-1/3"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("3/4"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/4"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[1].point[0] - mpq_class("1/4"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[1].point[1] - mpq_class("3/4"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[2].point[0] - mpq_class("1/2"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[2].point[1] - mpq_class("1/2"))) < eps);
  }
}

TEST(QRuleTest, GrundammMoellerBarycentric2D) {
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = buildGrundammMoeller<mpf_class, 2>(1);
    const auto &nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    ASSERT_TRUE(abs(mpf_class(nodes[0].weight - mpf_class("1"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("1/3"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/3"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[2] - mpq_class("1/3"))) < eps);
  }
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = buildGrundammMoeller<mpf_class, 2>(3);
    const auto &nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    using vmath::abs;
    ASSERT_TRUE(abs(mpf_class(nodes[0].weight - mpq_class("25/48"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[1].weight - mpq_class("25/48"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[2].weight - mpq_class("25/48"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[3].weight - mpq_class("-9/16"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("3/5"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/5"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[2] - mpq_class("1/5"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[1].point[0] - mpq_class("1/5"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[1].point[1] - mpq_class("3/5"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[1].point[2] - mpq_class("1/5"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[2].point[0] - mpq_class("1/5"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[2].point[1] - mpq_class("1/5"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[2].point[2] - mpq_class("3/5"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[3].point[0] - mpq_class("1/3"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[3].point[1] - mpq_class("1/3"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[3].point[2] - mpq_class("1/3"))) < eps);
  }
}

TEST(QRuleTest, GrundammMoellerBarycentric3D) {
  {
    constexpr std::size_t precision = 256;
    mpf_set_default_prec(precision);

    const auto qrule = buildGrundammMoeller<mpf_class, 3>(1);
    const auto &nodes = qrule.nodes;
    const mpf_class eps = vmath::epsilon<mpf_class>();
    using vmath::abs;
    ASSERT_TRUE(abs(mpf_class(nodes[0].weight - mpq_class("1"))) < eps);

    ASSERT_TRUE(abs(mpf_class(nodes[0].point[0] - mpq_class("1/4"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[1] - mpq_class("1/4"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[2] - mpq_class("1/4"))) < eps);
    ASSERT_TRUE(abs(mpf_class(nodes[0].point[3] - mpq_class("1/4"))) < eps);
  }
}

TEST(QRuleTest, GrundammMoeller2DGMPTest) {
  constexpr std::size_t precision = 256;
  constexpr std::size_t max_deg = 24;
  mpf_set_default_prec(precision);
  const mpf_class eps = vmath::epsilon<mpf_class>();

  const auto integrals_ex = buildIntegrals2D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg; pdeg += 2) {
    const auto qrule_bary_mpf = buildGrundammMoeller<mpf_class, 2>(pdeg);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        mpf_class integral = 0.0;
        for (std::size_t k = 0; k < qrule_mpf.nodes.size(); ++k) {
          const mpf_class x = qrule_mpf.nodes[k].point[0];
          const mpf_class y = qrule_mpf.nodes[k].point[1];
          integral +=
              qrule_mpf.nodes[k].weight * vmath::upow(x, i) * vmath::upow(y, j);
        }
        mpf_class err = vmath::abs(mpf_class(integral - integrals_ex[i][j]));
        ASSERT_TRUE(err < eps);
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
    const auto qrule_bary_mpf = buildGrundammMoeller<mpf_class, 2>(pdeg);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const auto qrule_d = castRule<mpf_class, double>(qrule_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        double integral = 0.0;
        for (std::size_t k = 0; k < qrule_mpf.nodes.size(); ++k) {
          const double x = qrule_d.nodes[k].point[0];
          const double y = qrule_d.nodes[k].point[1];
          integral +=
              qrule_d.nodes[k].weight * vmath::upow(x, i) * vmath::upow(y, j);
        }
        ASSERT_NEAR(integral, integrals_ex[i][j].get_d(), 1e-10);
      }
    }
  }
}

TEST(QRuleTest, GrundammMoeller3DTest) {
  constexpr std::size_t precision = 256;
  constexpr std::size_t max_deg = 34;
  mpf_set_default_prec(precision);
  const mpf_class eps = vmath::epsilon<mpf_class>();

  const auto integrals_ex = buildIntegrals2D(max_deg);
  for (std::size_t pdeg = 1; pdeg < max_deg; pdeg += 2) {
    const auto qrule_bary_mpf = buildGrundammMoeller<mpf_class, 2>(pdeg);
    const auto qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
    const auto qrule_d = castRule<mpf_class, double>(qrule_mpf);
    const std::size_t deg = qrule_mpf.degree;

    for (std::size_t i = 0; i < deg + 1; ++i) {
      for (std::size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        double integral = 0.0;
        for (std::size_t k = 0; k < qrule_mpf.nodes.size(); ++k) {
          const double x = qrule_d.nodes[k].point[0];
          const double y = qrule_d.nodes[k].point[1];
          integral +=
              qrule_d.nodes[k].weight * vmath::upow(x, i) * vmath::upow(y, j);
        }
        ASSERT_NEAR(integral, integrals_ex[i][j].get_d(), 1e-10);
      }
    }
  }
}
}  // namespace qrule
}  // namespace vulpes