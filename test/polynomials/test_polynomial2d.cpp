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

#include "vulpes/polynomials/polynomial2d.hpp"

namespace vulpes {
namespace polynomial {

template <typename T>
class Polynomial2DTest1 : public ::testing::Test {
 protected:
  static constexpr bool IsSpaceP = T::value;
  using Poly = Polynomial2D<double, IsSpaceP>;

  void SetUp() override {
    poly.coef(0, 0) = 0;
    poly.coef(2, 0) = 2;
    poly.coef(1, 1) = 3;
    poly.coef(0, 2) = 4;
  }

  Poly poly = Poly(3);
};

template <typename T>
class Polynomial2DTest2 : public ::testing::Test {
 protected:
  static constexpr bool IsSpaceP = T::value;
  using Poly = Polynomial2D<double, IsSpaceP>;
  void SetUp() override {
    poly.coef(0, 0) = 1;  // constant
    poly.coef(3, 0) = 2;  // x^3
    poly.coef(2, 1) = 3;  // x^2y
    poly.coef(1, 2) = 4;  // xy^2
    poly.coef(0, 3) = 5;  // y^3
  }
  Poly poly = Poly(4);  // Order 3 requires size 4
};

using Polynomial2DTypes = ::testing::Types<std::true_type, std::false_type>;
TYPED_TEST_SUITE(Polynomial2DTest1, Polynomial2DTypes);
TYPED_TEST_SUITE(Polynomial2DTest2, Polynomial2DTypes);

TYPED_TEST(Polynomial2DTest1, DerivativeX) {
  const auto der_x = this->poly.derivative(0);

  // Expected: 4x + 3y
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0), 4);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1), 3);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 2), 0);
  if constexpr (!std::decay_t<decltype(*this)>::IsSpaceP) {
    EXPECT_DOUBLE_EQ(der_x.coef(2, 2), 0);
  }
}

TEST(Polynomial2DTest3, DerivativeX) {
  Polynomial2D<double, false> poly(3);
  poly.coef(0, 0) = 0;
  poly.coef(2, 0) = 2;
  poly.coef(1, 1) = 3;
  poly.coef(0, 2) = 4;
  poly.coef(2, 2) = 5;
  const auto der_x = poly.derivative(0);

  // Expected: 4x + 3y + 10xy^2
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0), 4);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1), 3);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 2), 10);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 2), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 1), 0);
}

TYPED_TEST(Polynomial2DTest1, DerivativeY) {
  const auto der_y = this->poly.derivative(1);

  // Expected: 3x + 8y
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0), 3);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1), 8);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 2), 0);
  if constexpr (!std::decay_t<decltype(*this)>::IsSpaceP) {
    EXPECT_DOUBLE_EQ(der_y.coef(2, 2), 0);
  }
}

TEST(Polynomial2DTest3, DerivativeY) {
  Polynomial2D<double, false> poly(3);
  poly.coef(0, 0) = 0;
  poly.coef(2, 0) = 2;
  poly.coef(1, 1) = 3;
  poly.coef(0, 2) = 4;
  poly.coef(2, 2) = 5;
  const auto der_y = poly.derivative(1);

  // Expected: 3x + 8y + 10x^2y
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0), 3);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1), 8);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 2), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 2), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 1), 10);
}

TYPED_TEST(Polynomial2DTest1, Gradient) {
  const auto grad = this->poly.gradient();

  // Check x component: 4x + 3y
  EXPECT_DOUBLE_EQ(grad[0].coef(1, 0), 4);
  EXPECT_DOUBLE_EQ(grad[0].coef(0, 1), 3);

  // Check y component: 3x + 8y
  EXPECT_DOUBLE_EQ(grad[1].coef(1, 0), 3);
  EXPECT_DOUBLE_EQ(grad[1].coef(0, 1), 8);
}

TYPED_TEST(Polynomial2DTest1, HigherOrderDerivative) {
  // Second derivative with respect to x should be constant (4)
  const auto der_x = this->poly.derivative(0);
  const auto der_xx = der_x.derivative(0);

  EXPECT_DOUBLE_EQ(der_xx.coef(0, 0), 4.0);

  // Mixed derivative \partial ^2/\partial x\partial y should be constant (3)
  const auto der_xy = der_x.derivative(1);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 0), 3.0);
}

TYPED_TEST(Polynomial2DTest2, DerivativeXHigherOrder) {
  const auto der_x = this->poly.derivative(0);

  // Test x^3 -> 3x^2
  EXPECT_DOUBLE_EQ(der_x.coef(2, 0), 6);
  // Test x^2y -> 2xy
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1), 6);
  // Test xy^2 -> y^2
  EXPECT_DOUBLE_EQ(der_x.coef(0, 2), 4);
  // Test constant and y^3 terms disappear in x derivative
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 3), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 2), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 1), 0);
}

TYPED_TEST(Polynomial2DTest2, DerivativeYHigherOrder) {
  const auto der_y = this->poly.derivative(1);

  // Test y^3 -> 3y^2
  EXPECT_DOUBLE_EQ(der_y.coef(0, 2), 15);
  // Test xy^2 -> 2xy
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1), 8);
  // Test x^2y -> x^2
  EXPECT_DOUBLE_EQ(der_y.coef(2, 0), 3);
  // Test constant and x^3 terms disappear in y derivative
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 3), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 2), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(3, 0), 0);
}

TYPED_TEST(Polynomial2DTest2, GradientHigherOrder) {
  const auto grad = this->poly.gradient();

  // Check x-component
  EXPECT_DOUBLE_EQ(grad[0].coef(2, 0), 6);  // from x^3
  EXPECT_DOUBLE_EQ(grad[0].coef(1, 1), 6);  // from x^2y
  EXPECT_DOUBLE_EQ(grad[0].coef(0, 2), 4);  // from xy^2

  // Check y-component
  EXPECT_DOUBLE_EQ(grad[1].coef(0, 2), 15);  // from y^3
  EXPECT_DOUBLE_EQ(grad[1].coef(1, 1), 8);   // from xy^2
  EXPECT_DOUBLE_EQ(grad[1].coef(2, 0), 3);   // from x^2y
}

TYPED_TEST(Polynomial2DTest2, SecondDerivatives) {
  const auto der_xx = this->poly.derivative(0).derivative(0);
  const auto der_yy = this->poly.derivative(1).derivative(1);
  const auto der_xy = this->poly.derivative(0).derivative(1);

  // Test x^3 -> 6x
  EXPECT_DOUBLE_EQ(der_xx.coef(1, 0), 12);
  EXPECT_DOUBLE_EQ(der_xx.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_xx.coef(0, 1), 6);
  EXPECT_DOUBLE_EQ(der_xx.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_xx.coef(1, 1), 0);
  // Test y^3 -> 6y
  EXPECT_DOUBLE_EQ(der_yy.coef(0, 1), 30);
  EXPECT_DOUBLE_EQ(der_yy.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_yy.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_yy.coef(1, 0), 8);
  EXPECT_DOUBLE_EQ(der_yy.coef(1, 1), 0);
  // Test x^2y -> 2x
  EXPECT_DOUBLE_EQ(der_xy.coef(1, 0), 6);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 1), 8);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_xy.coef(1, 1), 0);
}

TYPED_TEST(Polynomial2DTest1, EvaluateAtPoint) {
  // Polynomial: 2x^2 + 3xy + 4y^2
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 0}), 0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 1}), 9);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 0}), 8);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 2}), 16);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 2}), 24);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 1}), 18);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 2}), 36);
}

TYPED_TEST(Polynomial2DTest2, EvaluateAtPoint) {
  // Polynomial: 1 + 2x^3 + 3x^2y + 4xy^2 + 5y^3
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 0}), 1);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 1}), 15);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 0}), 17);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 2}), 41);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 1}), 42);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 2}), 65);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 2}), 113);
}

TEST(Polynomial2DTest3, EvaluateAtPoint) {
  Polynomial2D<double, false> poly(3);
  poly.coef(0, 0) = 0;
  poly.coef(2, 0) = 2;
  poly.coef(1, 1) = 3;
  poly.coef(0, 2) = 4;
  poly.coef(2, 2) = 5;

  EXPECT_DOUBLE_EQ(poly.evaluate({0, 0}), 0);
  EXPECT_DOUBLE_EQ(poly.evaluate({1, 1}), 9 + 5);
  EXPECT_DOUBLE_EQ(poly.evaluate({2, 0}), 8 + 5 * 0);
  EXPECT_DOUBLE_EQ(poly.evaluate({0, 2}), 16 + 5 * 0);
  EXPECT_DOUBLE_EQ(poly.evaluate({1, 2}), 24 + 5 * 4);
  EXPECT_DOUBLE_EQ(poly.evaluate({2, 1}), 18 + 5 * 4);
  EXPECT_DOUBLE_EQ(poly.evaluate({2, 2}), 36 + 5 * 16);
}

TYPED_TEST(Polynomial2DTest2, Cast) {
  const auto poly_int = this->poly.template to<int>();
  // Polynomial: 1 + 2x^3 + 3x^2y + 4xy^2 + 5y^3
  EXPECT_EQ(poly_int.evaluate({0, 0}), 1);
  EXPECT_EQ(poly_int.evaluate({1, 1}), 15);
  EXPECT_EQ(poly_int.evaluate({2, 0}), 17);
  EXPECT_EQ(poly_int.evaluate({0, 2}), 41);
  EXPECT_EQ(poly_int.evaluate({2, 1}), 42);
  EXPECT_EQ(poly_int.evaluate({1, 2}), 65);
  EXPECT_EQ(poly_int.evaluate({2, 2}), 113);
}

TYPED_TEST(Polynomial2DTest1, SumOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of smaller dimension
  Poly smaller_poly(2);          // Smaller dimension
  smaller_poly.coef(0, 0) = 5;   // Constant term
  smaller_poly.coef(1, 0) = 1;   // x term
  smaller_poly.coef(0, 1) = -1;  // y term

  // Sum the polynomials
  const Poly result = this->poly + smaller_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), 5);
  EXPECT_DOUBLE_EQ(result.coef(2, 0), 2);
  EXPECT_DOUBLE_EQ(result.coef(1, 1), 3);
  EXPECT_DOUBLE_EQ(result.coef(0, 2), 4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 1);
  EXPECT_DOUBLE_EQ(result.coef(0, 1), -1);
}

TYPED_TEST(Polynomial2DTest2, SumOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of larger dimension
  Poly larger_poly(5);          // Larger dimension
  larger_poly.coef(0, 0) = 1;   // Constant term
  larger_poly.coef(4, 0) = 2;   // x^4 term
  larger_poly.coef(3, 1) = 1;   // x^3y term
  larger_poly.coef(0, 4) = -3;  // y^4 term

  // Sum the polynomials
  const Poly result = this->poly + larger_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), 2);   // Constant term: 1 + 1
  EXPECT_DOUBLE_EQ(result.coef(3, 0), 2);   // x^3 term: 2 + 0
  EXPECT_DOUBLE_EQ(result.coef(2, 1), 3);   // x^2y term: 3 + 0
  EXPECT_DOUBLE_EQ(result.coef(1, 2), 4);   // xy^2 term: 4 + 0
  EXPECT_DOUBLE_EQ(result.coef(0, 3), 5);   // y^3 term: 5 + 0
  EXPECT_DOUBLE_EQ(result.coef(4, 0), 2);   // x^4 term: 0 + 2
  EXPECT_DOUBLE_EQ(result.coef(3, 1), 1);   // x^3y term: 0 + 1
  EXPECT_DOUBLE_EQ(result.coef(0, 4), -3);  // y^4 term: 0 - 3
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 0);   // Nonexistent term
}

TEST(Polynomial2DTest3, SumOperatorDifferentDimensions) {
  Polynomial2D<double, false> p1(2), p2(2);
  p1.coef(0, 0) = 0;
  p1.coef(1, 0) = 1;
  p1.coef(0, 1) = 2;
  p1.coef(1, 1) = 3;
  p2.coef(0, 0) = 4;
  p2.coef(1, 0) = 5;
  p2.coef(0, 1) = 6;
  p2.coef(1, 1) = 7;

  // Sum the polynomials
  const auto result = p1 + p2;

  EXPECT_DOUBLE_EQ(result.coef(0, 0), 4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 6);
  EXPECT_DOUBLE_EQ(result.coef(0, 1), 8);
  EXPECT_DOUBLE_EQ(result.coef(1, 1), 10);
}

TEST(Polynomial2DTest3, SubtractionOperatorDifferentDimensions) {
  Polynomial2D<double, false> p1(2), p2(2);
  p1.coef(0, 0) = 0;
  p1.coef(1, 0) = 1;
  p1.coef(0, 1) = 2;
  p1.coef(1, 1) = 3;
  p2.coef(0, 0) = 4;
  p2.coef(1, 0) = 5;
  p2.coef(0, 1) = 6;
  p2.coef(1, 1) = 7;

  // Sum the polynomials
  const auto result = p1 - p2;

  EXPECT_DOUBLE_EQ(result.coef(0, 0), -4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0), -4);
  EXPECT_DOUBLE_EQ(result.coef(0, 1), -4);
  EXPECT_DOUBLE_EQ(result.coef(1, 1), -4);
}

TYPED_TEST(Polynomial2DTest1, SubtractionOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of smaller dimension
  Poly smaller_poly(2);          // Smaller dimension
  smaller_poly.coef(0, 0) = 5;   // Constant term
  smaller_poly.coef(1, 0) = 1;   // x term
  smaller_poly.coef(0, 1) = -1;  // y term

  // Subtract the polynomials
  const Poly result = this->poly - smaller_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), -5);  // Constant term: 0 - 5
  EXPECT_DOUBLE_EQ(result.coef(2, 0), 2);   // x^2 term: 2 - 0
  EXPECT_DOUBLE_EQ(result.coef(1, 1), 3);   // xy term: 3 - 0
  EXPECT_DOUBLE_EQ(result.coef(0, 2), 4);   // y^2 term: 4 - 0
  EXPECT_DOUBLE_EQ(result.coef(1, 0), -1);  // x term: 0 - 1
  EXPECT_DOUBLE_EQ(result.coef(0, 1), 1);   // y term: 0 - (-1)
}

TEST(Polynomial2DTest3, SubtractionOperatorDifferentDimensionsLarger) {
  Polynomial2D<double, false> p1(2), p2(3);
  p1.coef(0, 0) = 0;
  p1.coef(1, 0) = 1;
  p1.coef(0, 1) = 2;
  p1.coef(1, 1) = 3;
  p2.coef(0, 0) = 4;
  p2.coef(1, 0) = 5;
  p2.coef(0, 1) = 6;
  p2.coef(1, 1) = 11;
  p2.coef(2, 2) = 9;

  // Sum the polynomials
  const auto result = p1 - p2;

  EXPECT_DOUBLE_EQ(result.coef(0, 0), -4);
  EXPECT_DOUBLE_EQ(result.coef(1, 0), -4);
  EXPECT_DOUBLE_EQ(result.coef(0, 1), -4);
  EXPECT_DOUBLE_EQ(result.coef(1, 1), -8);
  EXPECT_DOUBLE_EQ(result.coef(2, 2), -9);
}

TYPED_TEST(Polynomial2DTest2, SubtractionOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of larger dimension
  Poly larger_poly(5);          // Larger dimension
  larger_poly.coef(0, 0) = 1;   // Constant term
  larger_poly.coef(4, 0) = 2;   // x^4 term
  larger_poly.coef(3, 1) = 1;   // x^3y term
  larger_poly.coef(0, 4) = -3;  // y^4 term

  // Subtract the polynomials
  const Poly result = this->poly - larger_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), 0);   // Constant term: 1 - 1
  EXPECT_DOUBLE_EQ(result.coef(3, 0), 2);   // x^3 term: 2 - 0
  EXPECT_DOUBLE_EQ(result.coef(2, 1), 3);   // x^2y term: 3 - 0
  EXPECT_DOUBLE_EQ(result.coef(1, 2), 4);   // xy^2 term: 4 - 0
  EXPECT_DOUBLE_EQ(result.coef(0, 3), 5);   // y^3 term: 5 - 0
  EXPECT_DOUBLE_EQ(result.coef(4, 0), -2);  // x^4 term: 0 - 2
  EXPECT_DOUBLE_EQ(result.coef(3, 1), -1);  // x^3y term: 0 - 1
  EXPECT_DOUBLE_EQ(result.coef(0, 4), 3);   // y^4 term: 0 - (-3)
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 0);   // Nonexistent term
}

TYPED_TEST(Polynomial2DTest1, MultiplicationDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Second polynomial: order 3
  Poly poly2(4);
  poly2.coef(0, 0) = 4;   // Constant term
  poly2.coef(1, 0) = 5;   // x term
  poly2.coef(0, 1) = 6;   // y term
  poly2.coef(2, 1) = 7;   // x^2y term
  poly2.coef(3, 0) = 11;  // x^3 term

  // Multiply the polynomials
  const auto result = this->poly * poly2;

  // poly1 = 2x^2 + 3xy + 4y^2
  // poly2 = 4 + 5x + 6y + 7x^2y + 11x^3
  EXPECT_DOUBLE_EQ(result.coef(5, 0), 22);
  EXPECT_DOUBLE_EQ(result.coef(4, 1), 47);
  EXPECT_DOUBLE_EQ(result.coef(3, 2), 65);
  EXPECT_DOUBLE_EQ(result.coef(3, 0), 10);
  EXPECT_DOUBLE_EQ(result.coef(2, 3), 28);
  EXPECT_DOUBLE_EQ(result.coef(2, 1), 27);
  EXPECT_DOUBLE_EQ(result.coef(2, 0), 8);
  EXPECT_DOUBLE_EQ(result.coef(1, 2), 38);
  EXPECT_DOUBLE_EQ(result.coef(1, 1), 12);
  EXPECT_DOUBLE_EQ(result.coef(0, 3), 24);
  EXPECT_DOUBLE_EQ(result.coef(0, 2), 16);
}

TEST(Polynomial2DTest3, MultiplicationDifferentDimensions) {
  Polynomial2D<double, false> p1(2), p2(3);
  p1.coef(0, 0) = 0;
  p1.coef(1, 0) = 1;
  p1.coef(0, 1) = 2;
  p1.coef(1, 1) = 3;
  p2.coef(0, 0) = 4;
  p2.coef(1, 0) = 5;
  p2.coef(0, 1) = 6;
  p2.coef(1, 1) = 11;
  p2.coef(2, 2) = 9;

  // Multiply the polynomials
  const auto result = p1 * p2;

  EXPECT_DOUBLE_EQ(result.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 4);
  EXPECT_DOUBLE_EQ(result.coef(0, 1), 8);
  EXPECT_DOUBLE_EQ(result.coef(1, 1), 28);
  EXPECT_DOUBLE_EQ(result.coef(1, 2), 40);
  EXPECT_DOUBLE_EQ(result.coef(2, 0), 5);
  EXPECT_DOUBLE_EQ(result.coef(2, 1), 26);
  EXPECT_DOUBLE_EQ(result.coef(2, 2), 33);
  EXPECT_DOUBLE_EQ(result.coef(3, 2), 9);
  EXPECT_DOUBLE_EQ(result.coef(2, 3), 18);
  EXPECT_DOUBLE_EQ(result.coef(3, 3), 27);
}

TYPED_TEST(Polynomial2DTest1, MultiplicationScalar) {
  const auto p1 = this->poly * 2.0;
  const auto p2 = 3.0 * this->poly;
  EXPECT_DOUBLE_EQ(p1.evaluate({1, 2}), 24 * 2);
  EXPECT_DOUBLE_EQ(p2.evaluate({1, 2}), 24 * 3);
}

}  // namespace polynomial
}  // namespace vulpes
