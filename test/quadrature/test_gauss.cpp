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

#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {
TEST(QRuleTest, GaussLegendreTest) {
  using namespace polynomial;
  constexpr std::size_t max_deg = 9;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  for (std::size_t qdeg = 1; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(qdeg, precision);
    const auto qrule_d = castRule<mpf_class, double>(qrule_mpf);
    // GL has exactness degree 2 * qdeg - 1
    for (std::size_t pdeg = 1; pdeg < (2 * qdeg - 1); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
      Polynomial<mpq_class> identity({1});
      Polynomial<mpq_class> test_poly = vmath::upow(poly_x_1, pdeg, identity);
      double exact_integral = test_poly.integrate(-1, 1).get_d();
      // gauss quadrature rule
      double integral = 0;
      for (const auto &node : qrule_d.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]).get_d();
      }

      ASSERT_NEAR(exact_integral, integral, 1e-13);
    }
  }
}

TEST(QRuleTest, GaussLegendreGMPTest) {
  using namespace polynomial;
  constexpr std::size_t max_deg = 16;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  for (std::size_t qdeg = 1; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLegendreQuadrature(qdeg, precision);
    // GL has exactness degree 2 * qdeg - 1
    for (std::size_t pdeg = 1; pdeg < (2 * qdeg - 1); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
      Polynomial<mpq_class> identity({1});
      Polynomial<mpf_class> test_poly =
          vmath::upow(poly_x_1, pdeg, identity).to<mpf_class>();
      mpf_class exact_integral = test_poly.integrate(-1, 1);
      // gauss quadrature rule
      mpf_class integral = 0;
      for (const auto &node : qrule_mpf.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]);
      }

      ASSERT_TRUE(vmath::abs(mpf_class(exact_integral - integral)) <
                  mpf_class("1e-64"));
    }
  }
}

TEST(QRuleTest, GaussLobattoTest) {
  using namespace polynomial;
  constexpr std::size_t max_deg = 9;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  for (std::size_t qdeg = 2; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(qdeg, precision);
    const auto qrule_d = castRule<mpf_class, double>(qrule_mpf);
    // GLL has exactness degree 2 * qdeg - 3
    for (std::size_t pdeg = 1; pdeg < (2 * qdeg - 3); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
      Polynomial<mpq_class> identity({1});
      Polynomial<mpq_class> test_poly = vmath::upow(poly_x_1, pdeg, identity);
      double exact_integral = test_poly.integrate(-1, 1).get_d();
      // gauss quadrature rule
      double integral = 0;
      for (const auto &node : qrule_d.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]).get_d();
      }
      ASSERT_NEAR(exact_integral, integral, 1e-13);
    }
  }
}

TEST(QRuleTest, GaussLobattoGMPTest) {
  using namespace polynomial;
  constexpr std::size_t max_deg = 16;
  constexpr std::size_t precision = 256;
  mpf_set_default_prec(precision);

  for (std::size_t qdeg = 2; qdeg < max_deg; ++qdeg) {
    const auto qrule_mpf = gmpGaussLobattoQuadrature(qdeg, precision);
    // GL has exactness degree 2 * qdeg - 3
    for (std::size_t pdeg = 1; pdeg < (2 * qdeg - 3); ++pdeg) {
      // we integrate (x - 1/2)^pdeg as test
      Polynomial<mpq_class> poly_x_1({mpq_class(-1, 2), 1});
      Polynomial<mpq_class> identity({1});
      Polynomial<mpf_class> test_poly =
          vmath::upow(poly_x_1, pdeg, identity).to<mpf_class>();
      mpf_class exact_integral = test_poly.integrate(-1, 1);
      // gauss quadrature rule
      mpf_class integral = 0;
      for (const auto &node : qrule_mpf.nodes) {
        integral += node.weight * test_poly.evaluate(node.point[0]);
      }
      std::cout << pdeg << " " << qdeg << " ";
      std::cout << exact_integral << " " << integral << " "
                << vmath::abs(mpf_class(exact_integral - integral))
                << std::endl;
      ASSERT_TRUE(vmath::abs(mpf_class(exact_integral - integral)) <
                  mpf_class("1e-64"));
    }
  }
}

}  // namespace qrule
}  // namespace vulpes