// ------------------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the vulpes authors.
// This file is part of vulpes.
//
// vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public License
// along with vulpes.  If not, see <http://www.gnu.org/licenses/>.
// ------------------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gtest/gtest.h>

#include <array>
#include <stdfloat>
#include <vulpes/quadrature/gauss.hpp>

namespace vulpes {
namespace quadrature {
namespace internal {
template <std::floating_point T> std::array<T, 3> HardcodedEvaluateLegendre(T x, size_t degree) {
    // values taken from https://en.wikipedia.org/wiki/Legendre_polynomials
    switch(degree) {
        case 0: return { 1.0, 0.0, 0.0 };
        case 1: return { x, 1.0, 0.0 };
        case 2: return { T(0.5) * (T(3.0) * x * x - T(1.0)), T(3.0) * x, 3.0 };
        case 3:
            return { T(0.5) * (T(5.0) * x * x * x - T(3.0) * x), T(7.5) * x * x - T(1.5), T(15.0) * x };
        case 4:
            return { T(0.125) * (T(35.0) * x * x * x * x - T(30.0) * x * x + T(3.0)),
                     T(2.5) * (T(7.0) * x * x * x - T(3.0) * x), T(52.5) * x * x - T(7.5) };
        default: throw std::invalid_argument("Invalid degree");
    }
}
} // namespace internal

// helper function to check floating point numbers relatively near each other
template <std::floating_point T>::testing::AssertionResult GeneralFloatingRelativeNear(T a, T b) {
    constexpr auto tol        = 20 * std::numeric_limits<T>::epsilon();
    const auto magnitude      = std::max(std::abs(a), std::abs(b));
    const auto magnitude_safe = magnitude == T(0) ? T(1) : magnitude;
    const auto diff           = std::abs(a - b);
    if(diff <= magnitude_safe * tol) {
        return ::testing::AssertionSuccess();
    } else {
        return ::testing::AssertionFailure()
        << "Relative difference is " << double(diff) << " which is greater than "
        << double(magnitude * tol) << " for lhs = " << double(a) << " and rhs = " << double(b);
    }
}

template <std::floating_point T>
::testing::AssertionResult GeneralFloatingAbsoluteNear(T a, T b, T tol) {
    const auto diff = std::abs(a - b);
    if(diff <= tol) {
        return ::testing::AssertionSuccess();
    } else {
        return ::testing::AssertionFailure()
        << "Relative difference is " << double(diff) << " which is greater than " << double(tol)
        << " for lhs = " << double(a) << " and rhs = " << double(b);
    }
}

// boilerplate for Typed Tests
// see:
// https://github.com/google/googletest/blob/main/docs/advanced.md#typed-tests
template <typename T> class TypedFloatingTest : public testing::Test {
    public:
    using FloatingType = T;
};

// WARNING: the valgrind VM messes with `long double` so the tests do not pass
//          if you put `long double` and run with `valgrind --tool=memcheck ...`
using EvaluationTypes = ::testing::Types<float, double, std::float128_t>;
TYPED_TEST_SUITE(TypedFloatingTest, EvaluationTypes);

// actual tests
TYPED_TEST(TypedFloatingTest, CheckLegendreEvaluation) {
    using T = typename TestFixture::FloatingType;
    for(size_t degree = 0; degree < 5; ++degree) {
        for(T x = -2.0; x <= 2.0; x += 0.1) {
            // functions to test
            const auto p_                    = EvaluateLegendre<T>(x, degree);
            const auto [p__, dp__]           = EvaluateLegendreDer<T>(x, degree);
            const auto [p___, dp___, ddp___] = EvaluateLegendreDer2<T>(x, degree);
            // reference values
            const auto [p, dp, ddp] = internal::HardcodedEvaluateLegendre<T>(x, degree);

            EXPECT_TRUE(GeneralFloatingRelativeNear(p, p_));
            EXPECT_TRUE(GeneralFloatingRelativeNear(p, p__));
            EXPECT_TRUE(GeneralFloatingRelativeNear(p, p___));
            EXPECT_TRUE(GeneralFloatingRelativeNear(dp, dp__));
            EXPECT_TRUE(GeneralFloatingRelativeNear(dp, dp___));
            EXPECT_TRUE(GeneralFloatingRelativeNear(ddp, ddp___));
        }
    }
}

TYPED_TEST(TypedFloatingTest, CheckGaussLegendre) {
    using T         = typename TestFixture::FloatingType;
    constexpr T TOL = 10 * std::numeric_limits<T>::epsilon();
    for(size_t degree = 0; degree < 9; ++degree) {
        const auto xwv = GaussLegendreQuadrature<T>(degree);
        // check some weights and points, values from
        // https://en.wikipedia.org/wiki/Gauss%E2%80%93Legendre_quadrature
        if(degree == 2) {
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[0][1], T(1.0)));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[1][1], T(1.0)));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[0][0], T(1.0) / std::sqrt(T(3))));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[1][0], -T(1.0) / std::sqrt(T(3))));
        } else if(degree == 3) {
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[0][1], T(5) / T(9)));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[1][1], T(8) / T(9)));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[2][1], T(5) / T(9)));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[0][0], std::sqrt(T(3) / T(5))));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[1][0], T(0)));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[2][0], -std::sqrt(T(3) / T(5))));
        } else if(degree == 4) {
            const auto w0 = (T(18) - std::sqrt(T(30))) / T(36);
            const auto w1 = (T(18) + std::sqrt(T(30))) / T(36);
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[0][1], w0));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[1][1], w1));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[2][1], w1));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[3][1], w0));
            const auto x0 = +std::sqrt(T(3) / T(7) + T(2) * std::sqrt(T(6) / T(5)) / T(7));
            const auto x1 = +std::sqrt(T(3) / T(7) - T(2) * std::sqrt(T(6) / T(5)) / T(7));
            const auto x2 = -std::sqrt(T(3) / T(7) - T(2) * std::sqrt(T(6) / T(5)) / T(7));
            const auto x3 = -std::sqrt(T(3) / T(7) + T(2) * std::sqrt(T(6) / T(5)) / T(7));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[0][0], x0));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[1][0], x1));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[2][0], x2));
            EXPECT_TRUE(GeneralFloatingRelativeNear(xwv[3][0], x3));
        }
        // check zeros residual is small
        for(const auto& xw : xwv) {
            const auto p = EvaluateLegendre<T>(xw[0], degree);
            EXPECT_TRUE(GeneralFloatingAbsoluteNear(p, T(0), TOL));
        }
    }
}
} // namespace quadrature
} // namespace vulpes