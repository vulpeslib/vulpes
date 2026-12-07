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

#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

template <typename T>
using Polynomial = polynomial::Polynomial<T>;

TEST(QRuleTest, GaussLegendreRefvalTest) {
  {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(1, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 2.0);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], 0.0);
  }
  {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(2, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 1.0);
    EXPECT_DOUBLE_EQ(nodes[1].weight, 1.0);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], 1. / std::sqrt(3.));
    EXPECT_DOUBLE_EQ(nodes[1].point[0], -1. / std::sqrt(3.));
  }
  {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(3, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 5.0 / 9.0);
    EXPECT_DOUBLE_EQ(nodes[1].weight, 8.0 / 9.0);
    EXPECT_DOUBLE_EQ(nodes[2].weight, 5.0 / 9.0);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], std::sqrt(3. / 5.));
    EXPECT_DOUBLE_EQ(nodes[1].point[0], 0.0);
    EXPECT_DOUBLE_EQ(nodes[2].point[0], -std::sqrt(3. / 5.));
  }
  {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(4, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    const double k_2_7sqrt_6_5 = (2.0 / 7.0) * std::sqrt(6.0 / 5.0);
    EXPECT_DOUBLE_EQ(nodes[0].weight, (18. - std::sqrt(30)) / 36.);
    EXPECT_DOUBLE_EQ(nodes[1].weight, (18. + std::sqrt(30)) / 36.);
    EXPECT_DOUBLE_EQ(nodes[2].weight, (18. + std::sqrt(30)) / 36.);
    EXPECT_DOUBLE_EQ(nodes[3].weight, (18. - std::sqrt(30)) / 36.);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], std::sqrt(3. / 7. + k_2_7sqrt_6_5));
    EXPECT_DOUBLE_EQ(nodes[1].point[0], std::sqrt(3. / 7. - k_2_7sqrt_6_5));
    EXPECT_DOUBLE_EQ(nodes[2].point[0], -std::sqrt(3. / 7. - k_2_7sqrt_6_5));
    EXPECT_DOUBLE_EQ(nodes[3].point[0], -std::sqrt(3. / 7. + k_2_7sqrt_6_5));
  }
}

TEST(QRuleTest, GaussLobattoRefvalTest) {
  {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(2, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 1.0);
    EXPECT_DOUBLE_EQ(nodes[1].weight, 1.0);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], 1.0);
    EXPECT_DOUBLE_EQ(nodes[1].point[0], -1.0);
  }
  {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(3, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 1. / 3.);
    EXPECT_DOUBLE_EQ(nodes[1].weight, 4. / 3.);
    EXPECT_DOUBLE_EQ(nodes[2].weight, 1. / 3.);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], 1.);
    EXPECT_DOUBLE_EQ(nodes[1].point[0], 0.0);
    EXPECT_DOUBLE_EQ(nodes[2].point[0], -1.);
  }
  {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(4, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 1. / 6.);
    EXPECT_DOUBLE_EQ(nodes[1].weight, 5. / 6.);
    EXPECT_DOUBLE_EQ(nodes[2].weight, 5. / 6.);
    EXPECT_DOUBLE_EQ(nodes[3].weight, 1. / 6.);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], 1.);
    EXPECT_DOUBLE_EQ(nodes[1].point[0], std::sqrt(1. / 5.));
    EXPECT_DOUBLE_EQ(nodes[2].point[0], -std::sqrt(1. / 5.));
    EXPECT_DOUBLE_EQ(nodes[3].point[0], -1.);
  }
  {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(5, 128);
    const auto qrule_d = castRule<double>(qrule_mpf);
    const auto& nodes = qrule_d.nodes;
    EXPECT_DOUBLE_EQ(nodes[0].weight, 1. / 10.);
    EXPECT_DOUBLE_EQ(nodes[1].weight, 49. / 90.);
    EXPECT_DOUBLE_EQ(nodes[2].weight, 32. / 45.);
    EXPECT_DOUBLE_EQ(nodes[3].weight, 49. / 90.);
    EXPECT_DOUBLE_EQ(nodes[4].weight, 1. / 10.);
    EXPECT_DOUBLE_EQ(nodes[0].point[0], 1.);
    EXPECT_DOUBLE_EQ(nodes[1].point[0], std::sqrt(3. / 7.));
    EXPECT_DOUBLE_EQ(nodes[2].point[0], 0.0);
    EXPECT_DOUBLE_EQ(nodes[3].point[0], -std::sqrt(3. / 7.));
    EXPECT_DOUBLE_EQ(nodes[4].point[0], -1.);
  }
}

TEST(QRuleTest, GaussLegendreTest) {
  constexpr std::size_t max_deg = 9;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  const Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
  const Polynomial<mpq_class> identity({1});

  for (std::size_t qdeg = 1; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(qdeg, precision);
    const auto qrule_d = castRule<double>(qrule_mpf);
    EXPECT_EQ(qrule_mpf.degree, 2 * qdeg - 1);
    EXPECT_EQ(qrule_d.degree, qrule_mpf.degree);
    // GL has exactness degree 2 * qdeg - 1
    for (std::size_t pdeg = 0; pdeg <= (2 * qdeg - 1); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      const Polynomial<mpq_class> test_poly =
          vmath::upow(poly_x_1, pdeg, identity);
      const double exact_integral = test_poly.integrate(-1, 1).get_d();
      // gauss quadrature rule
      double integral = 0;
      for (const auto& node : qrule_d.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]).get_d();
      }

      EXPECT_NEAR(exact_integral, integral, 1e-13);
    }
  }
}

TEST(QRuleTest, GaussLegendreGMPTest) {
  constexpr std::size_t max_deg = 16;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  const Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
  const Polynomial<mpq_class> identity({1});

  for (std::size_t qdeg = 1; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(qdeg, precision);
    // GL has exactness degree 2 * qdeg - 1
    for (std::size_t pdeg = 0; pdeg <= (2 * qdeg - 1); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      const Polynomial<mpf_class> test_poly =
          vmath::upow(poly_x_1, pdeg, identity).to<mpf_class>();
      const mpf_class exact_integral = test_poly.integrate(-1, 1);
      // gauss quadrature rule
      mpf_class integral = 0;
      for (const auto& node : qrule_mpf.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]);
      }

      EXPECT_TRUE(
          vmath::abs(mpf_class(exact_integral - integral)) <
          vmath::epsilon(integral));
    }
  }
}

TEST(QRuleTest, GaussLobattoTest) {
  constexpr std::size_t max_deg = 9;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  const Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
  const Polynomial<mpq_class> identity({1});

  for (std::size_t qdeg = 2; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(qdeg, precision);
    const auto qrule_d = castRule<double>(qrule_mpf);
    EXPECT_EQ(qrule_mpf.degree, 2 * qdeg - 3);
    EXPECT_EQ(qrule_d.degree, qrule_mpf.degree);
    // GLL has exactness degree 2 * qdeg - 3
    for (std::size_t pdeg = 0; pdeg <= (2 * qdeg - 3); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      const Polynomial<mpq_class> test_poly =
          vmath::upow(poly_x_1, pdeg, identity);
      const double exact_integral = test_poly.integrate(-1, 1).get_d();
      // gauss quadrature rule
      double integral = 0;
      for (const auto& node : qrule_d.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]).get_d();
      }
      EXPECT_NEAR(exact_integral, integral, 1e-13);
    }
  }
}

TEST(QRuleTest, GaussLobattoGMPTest) {
  constexpr std::size_t max_deg = 16;
  constexpr std::size_t precision = 512;
  mpf_set_default_prec(precision);

  const Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
  const Polynomial<mpq_class> identity({1});

  for (std::size_t qdeg = 2; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(qdeg, precision);
    // GL has exactness degree 2 * qdeg - 3
    for (std::size_t pdeg = 0; pdeg <= (2 * qdeg - 3); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      const Polynomial<mpf_class> test_poly =
          vmath::upow(poly_x_1, pdeg, identity).to<mpf_class>();
      const mpf_class exact_integral = test_poly.integrate(-1, 1);
      // gauss quadrature rule
      mpf_class integral = 0;
      for (const auto& node : qrule_mpf.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]);
      }
      EXPECT_TRUE(
          vmath::abs(mpf_class(exact_integral - integral)) <
          vmath::epsilon(integral));
    }
  }
}

TEST(QRuleTest, GaussTensorDegree) {
  const auto single = gmpGaussLegendreQuadrature(1, 128);
  EXPECT_EQ(buildTensorQuadrature<1>(single).degree, 1U);
  EXPECT_EQ(buildTensorQuadrature<2>(single).degree, 1U);
  EXPECT_EQ(buildTensorQuadrature<3>(single).degree, 1U);
  for (std::size_t n = 2; n <= 4; ++n) {
    const auto legendre = gmpGaussLegendreQuadrature(n, 128);
    const auto lobatto = gmpGaussLobattoQuadrature(n, 128);
    for (const auto* rule : {&legendre, &lobatto}) {
      EXPECT_EQ(buildTensorQuadrature<1>(*rule).degree, rule->degree);
      EXPECT_EQ(buildTensorQuadrature<2>(*rule).degree, rule->degree);
      const auto tensor3 = buildTensorQuadrature<3>(*rule);
      EXPECT_EQ(tensor3.degree, rule->degree);
      EXPECT_EQ(castRule<double>(tensor3).degree, rule->degree);
    }
  }
}

TEST(QRuleTest, GaussTensor2DTest) {
  constexpr std::size_t max_deg = 12;
  constexpr std::size_t precision = 512;

  // we integrate (x - 1/2)^i (y + 1/2)^j as test
  const Polynomial<mpq_class> poly_xm1({mpq_class(-1, 2), 1});
  const Polynomial<mpq_class> poly_xp1({mpq_class(1, 2), 1});
  const Polynomial<mpq_class> identity({1});

  for (std::size_t qdeg = 1; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(qdeg, precision);
    const auto qrule_tensor_mpf = buildTensorQuadrature<2>(qrule_mpf);
    const auto qrule_d = castRule<double>(qrule_tensor_mpf);

    for (std::size_t i = 1; i < (2 * qdeg - 1); ++i) {
      const Polynomial<mpq_class> test_poly_x =
          vmath::upow(poly_xm1, i, identity);
      const mpq_class exact_integral_x = test_poly_x.integrate(-1, 1);
      for (std::size_t j = 0; j < (2 * qdeg - 1); ++j) {
        const Polynomial<mpq_class> test_poly_y =
            vmath::upow(poly_xp1, j, identity);
        const mpq_class exact_integral_y = test_poly_y.integrate(-1, 1);

        const double exact_integral =
            mpq_class(exact_integral_x * exact_integral_y).get_d();

        // gauss quadrature rule
        double integral = 0;
        for (const auto& node : qrule_d.nodes) {
          integral += node.weight *
                      test_poly_x.evaluate(node.point[0]).get_d() *
                      test_poly_y.evaluate(node.point[1]).get_d();
        }
        if (qdeg < 4) {
          EXPECT_NEAR(exact_integral, integral, 1e-14);
        }
        if (qdeg < 8) {
          EXPECT_NEAR(exact_integral, integral, 1e-12);
        }
        EXPECT_NEAR(exact_integral, integral, 1e-9);
      }
    }
  }
}

TEST(QRuleTest, GaussTensor3DTest) {
  constexpr std::size_t max_deg = 7;
  constexpr std::size_t precision = 512;

  // we integrate (x - 1/2)^i (y + 1/2)^j (z + 1/3)^k as test
  const Polynomial<mpq_class> poly_xm1({mpq_class(-1, 2), 1});
  const Polynomial<mpq_class> poly_xp1({mpq_class(1, 2), 1});
  const Polynomial<mpq_class> poly_xp3({mpq_class(1, 3), 1});
  const Polynomial<mpq_class> identity({1});

  for (std::size_t qdeg = 1; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(qdeg, precision);
    const auto qrule_tensor_mpf = buildTensorQuadrature<3>(qrule_mpf);
    const auto qrule_d = castRule<double>(qrule_tensor_mpf);

    for (std::size_t i = 1; i < (2 * qdeg - 1); ++i) {
      const Polynomial<mpq_class> test_poly_x =
          vmath::upow(poly_xm1, i, identity);
      const mpq_class exact_integral_x = test_poly_x.integrate(-1, 1);
      for (std::size_t j = 0; j < (2 * qdeg - 1); ++j) {
        const Polynomial<mpq_class> test_poly_y =
            vmath::upow(poly_xp1, j, identity);
        const mpq_class exact_integral_y = test_poly_y.integrate(-1, 1);

        for (std::size_t k = 0; k < (2 * qdeg - 1); ++k) {
          const Polynomial<mpq_class> test_poly_z =
              vmath::upow(poly_xp3, k, identity);
          const mpq_class exact_integral_z = test_poly_z.integrate(-1, 1);

          const double exact_integral =
              mpq_class(exact_integral_x * exact_integral_y * exact_integral_z)
                  .get_d();

          // gauss quadrature rule
          double integral = 0;
          for (const auto& node : qrule_d.nodes) {
            integral += node.weight *
                        test_poly_x.evaluate(node.point[0]).get_d() *
                        test_poly_y.evaluate(node.point[1]).get_d() *
                        test_poly_z.evaluate(node.point[2]).get_d();
          }
          if (qdeg < 4) {
            EXPECT_NEAR(exact_integral, integral, 1e-14);
          }
          EXPECT_NEAR(exact_integral, integral, 1e-12);
        }
      }
    }
  }
}

}  // namespace qrule
}  // namespace vulpes
