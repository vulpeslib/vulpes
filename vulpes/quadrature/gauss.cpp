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

#include "vulpes/quadrature/gauss.hpp"

#include <gmp.h>
#include <gmpxx.h>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "vulpes/polynomials/polynomial.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qrule {

QuadratureRule1Dmp gmpGaussLegendreQuadrature(std::size_t n,
                                              std::size_t precision) {
  assert(n > 0 && "Gauss-Legendre quadrature requires at least 1 points");
  mpf_set_default_prec(precision);
  if (n == 1) {
    QuadratureRule1Dmp quadrature_rule;
    quadrature_rule.nodes.resize(1);
    quadrature_rule.nodes[0].point[0] = mpf_class(0);
    quadrature_rule.nodes[0].weight = mpf_class(2);
    return quadrature_rule;
  }

  // compute legendre polynomials and its derivatives
  const auto legendre_mpq = polynomial::buildLegendrePolynomials<mpq_class>(n);
  std::vector<polynomial::Polynomial<mpf_class>> legendre_polynomials;
  std::vector<polynomial::Polynomial<mpf_class>> legendre_polynomials_der;
  for (const auto& poly : legendre_mpq) {
    legendre_polynomials.push_back(poly.to<mpf_class>());
    legendre_polynomials_der.push_back(poly.derivative().to<mpf_class>());
  }

  // compute the quadrature points
  QuadratureRule1Dmp quadrature_rule;
  quadrature_rule.nodes.resize(n);
  for (std::size_t i = 0; i < n / 2; ++i) {
    // initial approximation, we use doubles since it is only a starting point
    mpf_class point =
        std::cos(vmath::pi<double>() * (static_cast<double>(i) + 0.75) /
                 (static_cast<double>(n) + 0.5));
    // the precision of mpf_class is variable, thus computed at runtime
    // maximum number of Newton's iterations
    const auto max_iter = precision / 4;
    // tolerance on the residual and the step size
    const mpf_class epsilon = vmath::epsilon<mpf_class>(point);
    for (int iter = 0; iter < max_iter; ++iter) {
      const mpf_class leg_n_p = legendre_polynomials[n].evaluate(point);
      const mpf_class leg_der_n_p = legendre_polynomials_der[n].evaluate(point);
      // Newton step
      const mpf_class delta = leg_n_p / leg_der_n_p;
      point -= delta;
      // check convergence
      if ((vmath::abs(delta) < 2 * epsilon) &&
          (vmath::abs(leg_n_p) < 2 * epsilon)) {
        break;
      }
      if (iter == max_iter - 1) {
        std::cerr << "WARNING: reached max iterations" << std::endl;
        assert(
            false &&
            "Newton's method did not converge for Gauss-Legendre quadrature");
      }
    }
    // set the quadrature point and its symmetric in [-1, 1]
    quadrature_rule.nodes[i].point[0] = point;
    quadrature_rule.nodes[n - i - 1].point[0] = -point;
    // compute weight and its symmetric in [-1, 1]
    const mpf_class leg_der_n_p = legendre_polynomials_der[n].evaluate(point);
    const mpf_class weight = mpf_class(2) / ((mpf_class(1) - point * point) *
                                             leg_der_n_p * leg_der_n_p);
    quadrature_rule.nodes[n - i - 1].weight = weight;
    quadrature_rule.nodes[i].weight = weight;
  }
  // handle the middle point if n is odd (x = 0)
  if (n % 2ULL) {
    const mpf_class leg_der_n_0 = legendre_polynomials_der[n][0];
    quadrature_rule.nodes[n / 2].weight =
        mpf_class(2) / (leg_der_n_0 * leg_der_n_0);
  }
  return quadrature_rule;
}

QuadratureRule1Dmp gmpGaussLobattoQuadrature(std::size_t n,
                                             std::size_t precision) {
  assert(n > 1 && "Gauss-Lobatto quadrature requires at least 2 points");
  mpf_set_default_prec(precision);
  if (n == 2) {
    QuadratureRule1Dmp quadrature_rule;
    quadrature_rule.nodes.resize(2);
    quadrature_rule.nodes[0].point[0] = mpf_class(1);
    quadrature_rule.nodes[1].point[0] = mpf_class(-1);
    quadrature_rule.nodes[0].weight = mpf_class(1);
    quadrature_rule.nodes[1].weight = mpf_class(1);
    return quadrature_rule;
  }

  // compute legendre polynomials and its derivatives
  const auto legendre_mpq = polynomial::buildLegendrePolynomials<mpq_class>(n);
  std::vector<polynomial::Polynomial<mpf_class>> legendre_polynomials;
  std::vector<polynomial::Polynomial<mpf_class>> legendre_polynomials_der;
  std::vector<polynomial::Polynomial<mpf_class>> legendre_polynomials_der2;
  for (const auto& poly : legendre_mpq) {
    legendre_polynomials.push_back(poly.to<mpf_class>());
    legendre_polynomials_der.push_back(poly.derivative().to<mpf_class>());
    legendre_polynomials_der2.push_back(
        poly.derivative().derivative().to<mpf_class>());
  }

  // compute rule
  QuadratureRule1Dmp quadrature_rule;
  quadrature_rule.nodes.resize(n);

  // set the endpoints
  quadrature_rule.nodes[0].point[0] = mpf_class(1);
  quadrature_rule.nodes.back().point[0] = mpf_class(-1);
  const mpf_class weight0 = mpq_class(2, n * (n - 1));
  quadrature_rule.nodes[0].weight = weight0;
  quadrature_rule.nodes.back().weight = weight0;

  // set the internal points
  for (std::size_t i = 1; i < n / 2; ++i) {
    // initial approximation, we use doubles since it is only a starting
    mpf_class point =
        std::cos(vmath::pi<double>() * (4.0 * static_cast<double>(i) + 1.0) /
                 (4.0 * (static_cast<double>(n) - 1.0) + 1.0));
    // the precision of mpf_class is variable, thus computed at runtime
    // maximum number of Newton's iterations
    const std::size_t max_iter = precision / 4;
    // tolerance on the residual and the step size
    const mpf_class epsilon = vmath::epsilon<mpf_class>(point);
    for (int iter = 0; iter < max_iter; ++iter) {
      const mpf_class leg_der_n_1_p =
          legendre_polynomials_der[n - 1].evaluate(point);
      const mpf_class leg_der2_n_1_p =
          legendre_polynomials_der2[n - 1].evaluate(point);
      // Newton step
      const mpf_class delta = leg_der_n_1_p / leg_der2_n_1_p;
      point -= delta;
      // check convergence
      if ((vmath::abs(delta) < 2 * epsilon) &&
          (vmath::abs(leg_der_n_1_p) < 2 * epsilon)) {
        break;
      }
      if (iter == max_iter - 1) {
        std::cerr << "WARNING: reached max iterations" << std::endl;
        assert(false &&
               "Newton's method did not converge for Gauss-Lobatto quadrature");
      }
    }
    // set the quadrature point and its symmetric in [-1, 1]
    quadrature_rule.nodes[i].point[0] = point;
    quadrature_rule.nodes[n - i - 1].point[0] = -point;
    // compute weight and its symmetric in [-1, 1]
    const mpf_class leg_n_1_p = legendre_polynomials[n - 1].evaluate(point);
    const mpf_class weight = weight0 / (leg_n_1_p * leg_n_1_p);
    quadrature_rule.nodes[n - i - 1].weight = weight;
    quadrature_rule.nodes[i].weight = weight;
  }
  // handle the middle point if n is odd (x = 0)
  if (n % 2ULL) {
    const mpf_class leg_n_1_0 = legendre_polynomials[n - 1][0];
    quadrature_rule.nodes[n / 2].weight = weight0 / (leg_n_1_0 * leg_n_1_0);
  }
  return quadrature_rule;
}

}  // namespace qrule
}  // namespace vulpes
