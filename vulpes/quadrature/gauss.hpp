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

#ifndef VULEPES_QUADRATURE_GAUSS_HPP_
#define VULEPES_QUADRATURE_GAUSS_HPP_

#include <array>
#include <cmath>
#include <concepts>
#include <limits>
#include <numbers>

namespace vulpes {
namespace quadrature {

/**
 * Evaluates the Legendre polynomial of degree n at the given value x.
 * Uses the Bonnet recursion formula.
 * Computations are stable only for $|x| < 1$
 *
 * @param x The value at which to evaluate the Legendre polynomial.
 * @param n The degree of the Legendre polynomial.
 * @return The value of the Legendre polynomial at x.
 */
template <std::floating_point T> T EvaluateLegendre(T x, size_t n) {
    if(n == 0) return 1.0;
    T p1 = 1.0;
    T p2 = x;
    T p3 = x;
    for(size_t i = 1; i < n; ++i) {
        p3 = (T(2ull * i + 1ull) * x * p2 - T(i) * p1) / T(i + 1ull);
        p1 = p2;
        p2 = p3;
    }
    return p3;
}

/**
 * Evaluate the Legendre polynomial and its derivative at a given point.
 * Uses the Bonnet recursion formula and (1) of
 * https://math.stackexchange.com/a/4751616 Computations are stable only for
 * $|x| < 1$
 *
 * @param x The point at which to evaluate the Legendre polynomial.
 * @param n The degree of the Legendre polynomial.
 * @return An array containing the value of the Legendre polynomial and its
 * derivative.
 */
template <std::floating_point T> std::array<T, 2> EvaluateLegendreDer(T x, size_t n) {
    if(n == 0) return { T(1.0), T(0.0) };
    T p1  = 1.0;
    T p2  = x;
    T p3  = x;
    T dp1 = 0.0;
    T dp2 = 1.0;
    T dp3 = 1.0;
    for(size_t i = 1; i < n; ++i) {
        p3  = (T(2ull * i + 1ull) * x * p2 - T(i) * p1) / T(i + 1ull);
        dp3 = T(i + 1ull) * p2 + x * dp2;
        p1  = p2;
        p2  = p3;
        dp1 = dp2;
        dp2 = dp3;
    }
    return { p3, dp3 };
}

/**
 * Evaluate the second derivative of the Legendre polynomial of degree n at a
 * given point x. Uses the Bonnet recursion formula and (1) of
 * https://math.stackexchange.com/a/4751616 Computations are stable only for
 * $|x| < 1$
 *
 * @param x The point at which to evaluate the second derivative.
 * @param n The degree of the Legendre polynomial.
 * @return An array containing the value of the Legendre polynomial, its first
 * derivative, and its second derivative.
 */
template <std::floating_point T> std::array<T, 3> EvaluateLegendreDer2(T x, size_t n) {
    if(n == 0) return { T(1.0), T(0.0), T(0.0) };
    T p1   = 1.0;
    T p2   = x;
    T p3   = x;
    T dp1  = 0.0;
    T dp2  = 1.0;
    T dp3  = 1.0;
    T ddp1 = 0.0;
    T ddp2 = 0.0;
    T ddp3 = 0.0;
    for(size_t i = 1; i < n; ++i) {
        p3   = (T(2ull * i + 1ull) * x * p2 - T(i) * p1) / T(i + 1ull);
        dp3  = T(i + 1ull) * p2 + x * dp2;
        ddp3 = (T(2ull * i + 1ull) * (T(2ull) * dp2 + x * ddp2) - T(i) * ddp1) / T(i + 1ull);
        p1   = p2;
        p2   = p3;
        dp1  = dp2;
        dp2  = dp3;
        ddp1 = ddp2;
        ddp2 = ddp3;
    }
    return { p3, dp3, ddp3 };
}

/**
 * Calculates the Gauss-Legendre quadrature points and weights for a given
 * number of points using the Newton's method.
 *
 * @param n The number of points for the quadrature.
 * @return A vector of arrays, where each array contains the x-coordinate and
 * weight of a quadrature point.
 */
template <std::floating_point T> std::vector<std::array<T, 2>> GaussLegendreQuadrature(size_t n) {
    if(n == 0) {
        return {};
    }
    if(n == 1) {
        return { { T(0), T(2) } };
    }
    std::vector<std::array<T, 2>> xw(n);
    for(size_t i = 0; i < n / 2; ++i) {
        // initial approximation
        xw[i][0]               = std::cos(std::numbers::pi_v<T> * (i + T(0.75)) / (n + T(0.5)));
        constexpr auto ITERMAX = 10 * sizeof(T);
        for(int iter = 0; iter < ITERMAX; ++iter) {
            const auto [px, pdx] = EvaluateLegendreDer(xw[i][0], n);
            // Newton method
            const auto delta = px / pdx;
            xw[i][0] -= delta;
            if(std::abs(delta) < std::numeric_limits<T>::epsilon()) break;
            // TODO: handle output in a more gracefull way
            if(iter == ITERMAX - 1) std::cout << "WARNING: reached max iterations" << std::endl;
        }
        xw[n - i - 1][0]     = -xw[i][0];
        const auto [px, pdx] = EvaluateLegendreDer(xw[i][0], n);
        const auto w         = T(2) / ((T(1) - xw[i][0] * xw[i][0]) * pdx * pdx);
        xw[i][1]             = w;
        xw[n - i - 1][1]     = w;
    }
    const auto [px, pdx] = EvaluateLegendreDer(T(0), n);
    xw[n / 2][1]         = T(2) / (pdx * pdx);
    return xw;
}

} // namespace quadrature
} // namespace vulpes

#endif // VULEPES_QUADRATURE_GAUSS_HPP_