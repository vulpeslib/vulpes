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

#include <numeric>

#include "vulpes/polynomials/polynomial3d.hpp"

namespace vulpes {
namespace polynomial {

// helper python script
/*
from sympy import symbols, diff

# Define variables
x, y, z = symbols('x y z')

# Define the polynomials
poly1 = 2*x**2 + 3*x*y + 4*y**2 + 5*x*z + 6*y*z + 7*z**2
poly2 = 1 + 2*x**3 + 3*x**2*y + 4*x*y**2 + 5*y**3 + 6*x**2*z + 7*y**2*z +
8*x*z**2 + 9*z**3

# Compute derivatives with respect to x, y, z
derivatives_poly1 = {
    'dx': diff(poly1, x),
    'dy': diff(poly1, y),
    'dz': diff(poly1, z),
}

derivatives_poly2 = {
    'dx': diff(poly2, x),
    'dy': diff(poly2, y),
    'dz': diff(poly2, z),
}

# Extract coefficients for each monomial in the derivatives
def extract_coefficients(expr):
    terms = expr.as_coefficients_dict()
    return [(key.as_ordered_terms(), float(value)) for key, value in
terms.items()]

coefficients_poly1 = {key: extract_coefficients(deriv) for key, deriv in
derivatives_poly1.items()} coefficients_poly2 = {key:
extract_coefficients(deriv) for key, deriv in derivatives_poly2.items()}

# Adjusting the output format for coefficients as required.

# Function to format the output as i, j, k, coef for each monomial
def format_coefficients(coefficients):
    for deriv_key, coeff_list in coefficients.items():
        for monomial, coef in coeff_list:
            # Extract i, j, k from the monomial (assumes x^i y^j z^k structure)
            i, j, k = 0, 0, 0
            for term in monomial:
                if term.has(x):
                    i += term.as_coeff_exponent(x)[1]
                if term.has(y):
                    j += term.as_coeff_exponent(y)[1]
                if term.has(z):
                    k += term.as_coeff_exponent(z)[1]
            print(f"{i}, {j}, {k}, {coef:.1f}")
    return

# Generate the formatted output
print("Polynomial 1 Derivatives:")
format_coefficients(coefficients_poly1)
print("Polynomial 2 Derivatives:")
format_coefficients(coefficients_poly2)

import numpy as np
pts = [
       np.random.randint(0, 4, size=3) for _ in range(20)
       ]

print("Eval poly2")
for pt in pts:
    point = {x: pt[0], y: pt[1], z: pt[2]}
    value_poly2 = poly2.subs(point).evalf()
    print(f"({pt[0]}, {pt[1]}, {pt[2]}), {value_poly2:6.1f}")

format_coefficients({"prod": extract_coefficients((poly1 * poly1).expand())})
*/

template <typename T>
class Polynomial3DTest1 : public ::testing::Test {
 protected:
  static constexpr bool IsSpaceP = T::value;
  using Poly = Polynomial3D<double, IsSpaceP>;

  void SetUp() override {
    poly.coef(0, 0, 0) = 0;
    poly.coef(2, 0, 0) = 2;  // x^2
    poly.coef(1, 1, 0) = 3;  // xy
    poly.coef(0, 2, 0) = 4;  // y^2
    poly.coef(1, 0, 1) = 5;  // xz
    poly.coef(0, 1, 1) = 6;  // yz
    poly.coef(0, 0, 2) = 7;  // z^2
  }

  Poly poly = Poly(3);
};

template <typename T>
class Polynomial3DTest2 : public ::testing::Test {
 protected:
  static constexpr bool IsSpaceP = T::value;
  using Poly = Polynomial3D<double, IsSpaceP>;
  void SetUp() override {
    poly.coef(0, 0, 0) = 1;  // constant
    poly.coef(3, 0, 0) = 2;  // x^3
    poly.coef(2, 1, 0) = 3;  // x^2y
    poly.coef(1, 2, 0) = 4;  // xy^2
    poly.coef(0, 3, 0) = 5;  // y^3
    poly.coef(2, 0, 1) = 6;  // x^2z
    poly.coef(0, 2, 1) = 7;  // y^2z
    poly.coef(1, 0, 2) = 8;  // xz^2
    poly.coef(0, 0, 3) = 9;  // z^3
  }
  Poly poly = Poly(4);
};

using Polynomial3DTypes = ::testing::Types<std::true_type, std::false_type>;
TYPED_TEST_SUITE(Polynomial3DTest1, Polynomial3DTypes);
TYPED_TEST_SUITE(Polynomial3DTest2, Polynomial3DTypes);

TYPED_TEST(Polynomial3DTest1, DerivativeX) {
  const auto der_x = this->poly.derivative(0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1, 0), 3.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0, 0), 4.0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0, 1), 5.0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 0, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 2, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0, 2), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1, 1), 0);
}

TYPED_TEST(Polynomial3DTest1, DerivativeY) {
  const auto der_y = this->poly.derivative(1);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0, 0), 3.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0, 1), 6.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1, 0), 8.0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 0, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 2, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0, 2), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1, 1), 0);
}

TYPED_TEST(Polynomial3DTest1, DerivativeZ) {
  const auto der_z = this->poly.derivative(2);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 0, 0), 5.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 1, 0), 6.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 0, 1), 14.0);
  EXPECT_DOUBLE_EQ(der_z.coef(2, 0, 0), 0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 2, 0), 0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 0, 2), 0);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 1, 0), 0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 1, 1), 0);
}

TYPED_TEST(Polynomial3DTest1, Gradient) {
  const auto grad = this->poly.gradient();
  const auto &der_x = grad[0];
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1, 0), 3.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0, 0), 4.0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0, 1), 5.0);
  const auto &der_y = grad[1];
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0, 0), 3.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0, 1), 6.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1, 0), 8.0);
  const auto &der_z = grad[2];
  EXPECT_DOUBLE_EQ(der_z.coef(1, 0, 0), 5.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 1, 0), 6.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 0, 1), 14.0);
}

TYPED_TEST(Polynomial3DTest2, DerivativeX) {
  const auto der_x = this->poly.derivative(0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 2, 0), 4.0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 0, 0), 6.0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0, 2), 8.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1, 0), 6.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0, 1), 12.);
  EXPECT_DOUBLE_EQ(der_x.coef(3, 0, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 3, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0, 3), 0);
}

TYPED_TEST(Polynomial3DTest2, DerivativeY) {
  const auto der_y = this->poly.derivative(1);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 0, 0), 3.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 2, 0), 15.0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1, 0), 8.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1, 1), 14.0);
  EXPECT_DOUBLE_EQ(der_y.coef(3, 0, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 3, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0, 3), 0);
}

TYPED_TEST(Polynomial3DTest2, DerivativeZ) {
  const auto der_z = this->poly.derivative(2);
  EXPECT_DOUBLE_EQ(der_z.coef(2, 0, 0), 6.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 2, 0), 7.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 0, 2), 27.0);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 0, 1), 16.0);
  EXPECT_DOUBLE_EQ(der_z.coef(3, 0, 0), 0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 3, 0), 0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 0, 3), 0);
}

TEST(Polynomial3DTest3, Derivative) {
  Polynomial3D<double, false> poly(2);
  poly.coef(1, 1, 1) = 3;
  const auto der_x = poly.derivative(0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1, 1), 3.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0, 1), 0.0);

  const auto der_y = poly.derivative(1);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0, 1), 3.0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0, 1), 0.0);

  const auto der_z = poly.derivative(2);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 1, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 1, 0), 3.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 1, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 0, 1), 0.0);
  EXPECT_DOUBLE_EQ(der_z.coef(1, 0, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 1, 0), 0.0);
  EXPECT_DOUBLE_EQ(der_z.coef(0, 0, 1), 0.0);
}

TYPED_TEST(Polynomial3DTest2, EvaluateAtPoint) {
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 3, 2}), 570.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 0, 1}), 10.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 2, 2}), 353.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 3, 3}), 568.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 2, 2}), 169.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 3, 3}), 705.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 2, 2}), 353.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({3, 1, 1}), 193.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 0, 1}), 66.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 1, 0}), 42.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 1, 3}), 369.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 1, 3}), 522.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 0, 1}), 10.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 3, 0}), 136.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({3, 3, 2}), 781.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 2, 2}), 169.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({3, 0, 3}), 676.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({3, 1, 0}), 99.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 2, 0}), 65.0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 3, 0}), 260.0);
}

TEST(Polynomial3DTest3, EvaluateAtPoint) {
  Polynomial3D<double, false> poly(3);
  poly.coef(2, 2, 1) = 3;
  poly.coef(2, 1, 2) = 5;
  poly.coef(1, 2, 2) = 7;
  poly.coef(2, 2, 2) = 11;

  EXPECT_DOUBLE_EQ(poly.evaluate({2, 2, 2}), 1184.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({2, 3, 0}), 0.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({3, 3, 1}), 1458.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({0, 1, 3}), 0.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({3, 2, 2}), 2496.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({3, 3, 3}), 11664.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({0, 1, 2}), 0.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({1, 3, 0}), 0.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({1, 2, 3}), 774.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({0, 3, 0}), 0.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({3, 2, 1}), 678.0);
  EXPECT_DOUBLE_EQ(poly.evaluate({1, 3, 3}), 1674.0);
}

TYPED_TEST(Polynomial3DTest2, Cast) {
  const auto poly_int = this->poly.template to<int>();
  EXPECT_EQ(this->poly.evaluate({2, 3, 2}), 570);
  EXPECT_EQ(this->poly.evaluate({0, 0, 1}), 10);
  EXPECT_EQ(this->poly.evaluate({2, 2, 2}), 353);
  EXPECT_EQ(this->poly.evaluate({0, 3, 3}), 568);
  EXPECT_EQ(this->poly.evaluate({0, 2, 2}), 169);
}

TYPED_TEST(Polynomial3DTest1, SumOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;
  Poly smaller_poly(3);
  smaller_poly.coef(0, 0, 1) = 5;
  smaller_poly.coef(2, 0, 0) = 1;

  const auto result = this->poly + smaller_poly;

  EXPECT_DOUBLE_EQ(result.coef(0, 0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(2, 0, 0), 3);
  EXPECT_DOUBLE_EQ(result.coef(1, 1, 0), 3);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 0), 4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 1), 5);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 1), 6);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 2), 7);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 1), 5);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 0), 0);
}

TYPED_TEST(Polynomial3DTest1, SumOperatorDifferentDimensionsLarger) {
  using Poly = typename TestFixture::Poly;
  Poly larger_poly(5);
  larger_poly.coef(0, 0, 1) = 5;
  larger_poly.coef(2, 0, 0) = 1;
  larger_poly.coef(4, 0, 0) = 13;

  const auto result = this->poly + larger_poly;

  EXPECT_DOUBLE_EQ(result.coef(0, 0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(2, 0, 0), 3);
  EXPECT_DOUBLE_EQ(result.coef(1, 1, 0), 3);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 0), 4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 1), 5);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 1), 6);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 2), 7);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 1), 5);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(4, 0, 0), 13);
  EXPECT_DOUBLE_EQ(result.coef(3, 1, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 3), 0);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 2), 0);
  EXPECT_DOUBLE_EQ(result.coef(2, 2, 0), 0);
}

TYPED_TEST(Polynomial3DTest1, SubtractionOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;
  Poly smaller_poly(3);
  smaller_poly.coef(0, 0, 1) = 5;
  smaller_poly.coef(2, 0, 0) = 1;

  const auto result = this->poly - smaller_poly;

  EXPECT_DOUBLE_EQ(result.coef(0, 0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(2, 0, 0), 1);
  EXPECT_DOUBLE_EQ(result.coef(1, 1, 0), 3);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 0), 4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 1), 5);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 1), 6);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 2), 7);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 1), -5);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 0), 0);
}

TYPED_TEST(Polynomial3DTest1, SubtractionOperatorDifferentDimensionsLarger) {
  using Poly = typename TestFixture::Poly;
  Poly larger_poly(5);
  larger_poly.coef(0, 0, 1) = 5;
  larger_poly.coef(2, 0, 0) = 1;
  larger_poly.coef(4, 0, 0) = 13;

  const auto result = this->poly - larger_poly;

  EXPECT_DOUBLE_EQ(result.coef(0, 0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(2, 0, 0), 1);
  EXPECT_DOUBLE_EQ(result.coef(1, 1, 0), 3);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 0), 4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 1), 5);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 1), 6);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 2), 7);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 1), -5);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(4, 0, 0), -13);
  EXPECT_DOUBLE_EQ(result.coef(3, 1, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 3), 0);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 2), 0);
  EXPECT_DOUBLE_EQ(result.coef(2, 2, 0), 0);
}

TEST(Polynomial3DTest3, SubtractionOperatorDifferentDimensionsLarger) {
  Polynomial3D<double, false> p1(2), p2(3);
  p1.coef(1, 1, 1) = 3;
  p2.coef(1, 1, 1) = 1;
  p2.coef(2, 2, 2) = -5;
  const auto result = p1 - p2;

  EXPECT_DOUBLE_EQ(result.coef(2, 2, 2), 5.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 1, 1), 2.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 0), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 2, 1), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 1, 2), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 2, 2), 0.0);
}

TYPED_TEST(Polynomial3DTest1, MultiplicationOperator) {
  const auto result = this->poly * this->poly;

  EXPECT_DOUBLE_EQ(result.coef(4, 0, 0), 4.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 4, 0), 16.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 4), 49.0);
  EXPECT_DOUBLE_EQ(result.coef(3, 1, 0), 12.0);
  EXPECT_DOUBLE_EQ(result.coef(3, 0, 1), 20.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 3, 0), 24.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 2, 0), 25.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 3, 1), 48.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 0, 2), 53.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 0, 3), 70.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 1, 3), 84.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 2, 2), 92.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 1, 1), 54.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 2, 1), 76.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 1, 2), 102.0);
}

TEST(Polynomial3DTest3, MultiplicationOperator) {
  Polynomial3D<double, false> p1(2), p2(3);
  p1.coef(1, 1, 1) = 3;
  p2.coef(1, 1, 1) = 1;
  p2.coef(2, 2, 2) = -5;
  const auto result = p1 * p2;

  EXPECT_DOUBLE_EQ(result.coef(1, 1, 1), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(0, 0, 0), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 2, 1), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(2, 1, 2), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(1, 2, 2), 0.0);
  EXPECT_DOUBLE_EQ(result.coef(3, 3, 3), -15);
  EXPECT_DOUBLE_EQ(result.coef(2, 2, 2), 3.0);
}

TYPED_TEST(Polynomial3DTest2, MultiplicationScalar) {
  const auto p1 = this->poly * 2.0;
  const auto p2 = 3.0 * this->poly;

  EXPECT_DOUBLE_EQ(p1.evaluate({2, 3, 2}), 2.0 * 570.0);
  EXPECT_DOUBLE_EQ(p1.evaluate({0, 0, 1}), 2.0 * 10.0);
  EXPECT_DOUBLE_EQ(p1.evaluate({2, 2, 2}), 2.0 * 353.0);
  EXPECT_DOUBLE_EQ(p1.evaluate({0, 3, 3}), 2.0 * 568.0);
  EXPECT_DOUBLE_EQ(p2.evaluate({2, 3, 2}), 3.0 * 570.0);
  EXPECT_DOUBLE_EQ(p2.evaluate({0, 0, 1}), 3.0 * 10.0);
  EXPECT_DOUBLE_EQ(p2.evaluate({2, 2, 2}), 3.0 * 353.0);
  EXPECT_DOUBLE_EQ(p2.evaluate({0, 3, 3}), 3.0 * 568.0);
}

}  // namespace polynomial
}  // namespace vulpes
