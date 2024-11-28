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
    poly.coef(3, 0) = 2;  // x³
    poly.coef(2, 1) = 3;  // x²y
    poly.coef(1, 2) = 4;  // xy²
    poly.coef(0, 3) = 5;  // y³
  }
  Poly poly = Poly(4);  // Order 3 requires size 4
};

using Polynomial2DTypes = ::testing::Types<std::true_type, std::false_type>;
TYPED_TEST_SUITE(Polynomial2DTest1, Polynomial2DTypes);
TYPED_TEST_SUITE(Polynomial2DTest2, Polynomial2DTypes);

TYPED_TEST(Polynomial2DTest1, DerivativeX) {
  auto der_x = this->poly.derivative(0);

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

TYPED_TEST(Polynomial2DTest1, DerivativeY) {
  auto der_y = this->poly.derivative(1);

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

TYPED_TEST(Polynomial2DTest1, Gradient) {
  auto grad = this->poly.gradient();

  // Check x component: 4x + 3y
  EXPECT_DOUBLE_EQ(grad[0].coef(1, 0), 4);
  EXPECT_DOUBLE_EQ(grad[0].coef(0, 1), 3);

  // Check y component: 3x + 8y
  EXPECT_DOUBLE_EQ(grad[1].coef(1, 0), 3);
  EXPECT_DOUBLE_EQ(grad[1].coef(0, 1), 8);
}

TYPED_TEST(Polynomial2DTest1, HigherOrderDerivative) {
  // Second derivative with respect to x should be constant (4)
  auto der_x = this->poly.derivative(0);
  auto der_xx = der_x.derivative(0);

  EXPECT_DOUBLE_EQ(der_xx.coef(0, 0), 4.0);

  // Mixed derivative ∂²/∂x∂y should be constant (3)
  auto der_xy = der_x.derivative(1);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 0), 3.0);
}

TYPED_TEST(Polynomial2DTest2, DerivativeXHigherOrder) {
  auto der_x = this->poly.derivative(0);

  // Test x³ -> 3x²
  EXPECT_DOUBLE_EQ(der_x.coef(2, 0), 6);
  // Test x²y -> 2xy
  EXPECT_DOUBLE_EQ(der_x.coef(1, 1), 6);
  // Test xy² -> y²
  EXPECT_DOUBLE_EQ(der_x.coef(0, 2), 4);
  // Test constant and y³ terms disappear in x derivative
  EXPECT_DOUBLE_EQ(der_x.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 1), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(0, 3), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 0), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(1, 2), 0);
  EXPECT_DOUBLE_EQ(der_x.coef(2, 1), 0);
}

TYPED_TEST(Polynomial2DTest2, DerivativeYHigherOrder) {
  auto der_y = this->poly.derivative(1);

  // Test y³ -> 3y²
  EXPECT_DOUBLE_EQ(der_y.coef(0, 2), 15);
  // Test xy² -> 2xy
  EXPECT_DOUBLE_EQ(der_y.coef(1, 1), 8);
  // Test x²y -> x²
  EXPECT_DOUBLE_EQ(der_y.coef(2, 0), 3);
  // Test constant and x³ terms disappear in y derivative
  EXPECT_DOUBLE_EQ(der_y.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(0, 3), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 0), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(1, 2), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(2, 1), 0);
  EXPECT_DOUBLE_EQ(der_y.coef(3, 0), 0);
}

TYPED_TEST(Polynomial2DTest2, GradientHigherOrder) {
  auto grad = this->poly.gradient();

  // Check x-component
  EXPECT_DOUBLE_EQ(grad[0].coef(2, 0), 6);  // from x³
  EXPECT_DOUBLE_EQ(grad[0].coef(1, 1), 6);  // from x²y
  EXPECT_DOUBLE_EQ(grad[0].coef(0, 2), 4);  // from xy²

  // Check y-component
  EXPECT_DOUBLE_EQ(grad[1].coef(0, 2), 15);  // from y³
  EXPECT_DOUBLE_EQ(grad[1].coef(1, 1), 8);   // from xy²
  EXPECT_DOUBLE_EQ(grad[1].coef(2, 0), 3);   // from x²y
}

TYPED_TEST(Polynomial2DTest2, SecondDerivatives) {
  auto der_xx = this->poly.derivative(0).derivative(0);
  auto der_yy = this->poly.derivative(1).derivative(1);
  auto der_xy = this->poly.derivative(0).derivative(1);

  // Test x³ -> 6x
  EXPECT_DOUBLE_EQ(der_xx.coef(1, 0), 12);
  EXPECT_DOUBLE_EQ(der_xx.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_xx.coef(0, 1), 6);
  EXPECT_DOUBLE_EQ(der_xx.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_xx.coef(1, 1), 0);
  // Test y³ -> 6y
  EXPECT_DOUBLE_EQ(der_yy.coef(0, 1), 30);
  EXPECT_DOUBLE_EQ(der_yy.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_yy.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_yy.coef(1, 0), 8);
  EXPECT_DOUBLE_EQ(der_yy.coef(1, 1), 0);
  // Test x²y -> 2x
  EXPECT_DOUBLE_EQ(der_xy.coef(1, 0), 6);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 0), 0);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 1), 8);
  EXPECT_DOUBLE_EQ(der_xy.coef(0, 2), 0);
  EXPECT_DOUBLE_EQ(der_xy.coef(1, 1), 0);
}

TYPED_TEST(Polynomial2DTest1, EvaluateAtPoint) {
  // Polynomial: 2x² + 3xy + 4y²
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 0}), 0);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 1}), 9);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 0}), 8);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 2}), 16);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 2}), 24);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 1}), 18);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 2}), 36);
}

TYPED_TEST(Polynomial2DTest2, EvaluateAtPoint) {
  // Polynomial: 1 + 2x³ + 3x²y + 4xy² + 5y³
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 0}), 1);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 1}), 15);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 0}), 17);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({0, 2}), 41);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 1}), 42);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({1, 2}), 65);
  EXPECT_DOUBLE_EQ(this->poly.evaluate({2, 2}), 113);
}

TYPED_TEST(Polynomial2DTest2, Cast) {
  auto poly_int = this->poly.template to<int>();
  // Polynomial: 1 + 2x³ + 3x²y + 4xy² + 5y³
  EXPECT_DOUBLE_EQ(poly_int.evaluate({0, 0}), 1);
  EXPECT_DOUBLE_EQ(poly_int.evaluate({1, 1}), 15);
  EXPECT_DOUBLE_EQ(poly_int.evaluate({2, 0}), 17);
  EXPECT_DOUBLE_EQ(poly_int.evaluate({0, 2}), 41);
  EXPECT_DOUBLE_EQ(poly_int.evaluate({2, 1}), 42);
  EXPECT_DOUBLE_EQ(poly_int.evaluate({1, 2}), 65);
  EXPECT_DOUBLE_EQ(poly_int.evaluate({2, 2}), 113);
}

TYPED_TEST(Polynomial2DTest1, SumOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of smaller dimension
  Poly smaller_poly(2);          // Smaller dimension
  smaller_poly.coef(0, 0) = 5;   // Constant term
  smaller_poly.coef(1, 0) = 1;   // x term
  smaller_poly.coef(0, 1) = -1;  // y term

  // Sum the polynomials
  Poly result = this->poly + smaller_poly;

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
  larger_poly.coef(4, 0) = 2;   // x⁴ term
  larger_poly.coef(3, 1) = 1;   // x³y term
  larger_poly.coef(0, 4) = -3;  // y⁴ term

  // Sum the polynomials
  Poly result = this->poly + larger_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), 2);   // Constant term: 1 + 1
  EXPECT_DOUBLE_EQ(result.coef(3, 0), 2);   // x³ term: 2 + 0
  EXPECT_DOUBLE_EQ(result.coef(2, 1), 3);   // x²y term: 3 + 0
  EXPECT_DOUBLE_EQ(result.coef(1, 2), 4);   // xy² term: 4 + 0
  EXPECT_DOUBLE_EQ(result.coef(0, 3), 5);   // y³ term: 5 + 0
  EXPECT_DOUBLE_EQ(result.coef(4, 0), 2);   // x⁴ term: 0 + 2
  EXPECT_DOUBLE_EQ(result.coef(3, 1), 1);   // x³y term: 0 + 1
  EXPECT_DOUBLE_EQ(result.coef(0, 4), -3);  // y⁴ term: 0 - 3
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 0);   // Nonexistent term
}

TYPED_TEST(Polynomial2DTest1, SubtractionOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of smaller dimension
  Poly smaller_poly(2);          // Smaller dimension
  smaller_poly.coef(0, 0) = 5;   // Constant term
  smaller_poly.coef(1, 0) = 1;   // x term
  smaller_poly.coef(0, 1) = -1;  // y term

  // Subtract the polynomials
  Poly result = this->poly - smaller_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), -5);  // Constant term: 0 - 5
  EXPECT_DOUBLE_EQ(result.coef(2, 0), 2);   // x² term: 2 - 0
  EXPECT_DOUBLE_EQ(result.coef(1, 1), 3);   // xy term: 3 - 0
  EXPECT_DOUBLE_EQ(result.coef(0, 2), 4);   // y² term: 4 - 0
  EXPECT_DOUBLE_EQ(result.coef(1, 0), -1);  // x term: 0 - 1
  EXPECT_DOUBLE_EQ(result.coef(0, 1), 1);   // y term: 0 - (-1)
}

TYPED_TEST(Polynomial2DTest2, SubtractionOperatorDifferentDimensions) {
  using Poly = typename TestFixture::Poly;

  // Set up a second polynomial of larger dimension
  Poly larger_poly(5);          // Larger dimension
  larger_poly.coef(0, 0) = 1;   // Constant term
  larger_poly.coef(4, 0) = 2;   // x⁴ term
  larger_poly.coef(3, 1) = 1;   // x³y term
  larger_poly.coef(0, 4) = -3;  // y⁴ term

  // Subtract the polynomials
  Poly result = this->poly - larger_poly;

  // Check the coefficients of the resulting polynomial
  EXPECT_DOUBLE_EQ(result.coef(0, 0), 0);   // Constant term: 1 - 1
  EXPECT_DOUBLE_EQ(result.coef(3, 0), 2);   // x³ term: 2 - 0
  EXPECT_DOUBLE_EQ(result.coef(2, 1), 3);   // x²y term: 3 - 0
  EXPECT_DOUBLE_EQ(result.coef(1, 2), 4);   // xy² term: 4 - 0
  EXPECT_DOUBLE_EQ(result.coef(0, 3), 5);   // y³ term: 5 - 0
  EXPECT_DOUBLE_EQ(result.coef(4, 0), -2);  // x⁴ term: 0 - 2
  EXPECT_DOUBLE_EQ(result.coef(3, 1), -1);  // x³y term: 0 - 1
  EXPECT_DOUBLE_EQ(result.coef(0, 4), 3);   // y⁴ term: 0 - (-3)
  EXPECT_DOUBLE_EQ(result.coef(1, 0), 0);   // Nonexistent term
}

}  // namespace polynomial
}  // namespace vulpes
