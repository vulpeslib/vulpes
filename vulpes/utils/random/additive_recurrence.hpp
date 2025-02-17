// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#ifndef VULPES_UTILS_RANDOM_ADDITIVE_RECURRENCE_HPP_
#define VULPES_UTILS_RANDOM_ADDITIVE_RECURRENCE_HPP_

#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <vector>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace random {

namespace internal {
/**
 * @brief Computes the solution to the equation \f$ x^{m+1} = x + 1 \f$ using
 * Newton's method.
 *
 * @param m The exponent parameter in the equation.
 * @return The computed root \f$ \phi_m \f$.
 *
 * @details
 * This function uses Newton's method to iteratively solve the equation \f$
 * x^{m+1} = x + 1 \f$. The iterative formula is: \f[ \phi_{n+1} = \phi_n -
 * \frac{\phi_n (\phi_n^m - 1) - 1}{(m+1) \phi_n^m - 1} \f] The iteration stops
 * when the change (\f$ \Delta\phi \f$) is smaller than twice the machine epsilon
 * for `double`.
 *
 * @note The function is part of the `internal` namespace and is intended for
 * internal use.
 */
inline double computePhiM(std::size_t m) {
  double phi = 1.0;
  constexpr std::size_t iter_max = 30;
  for (std::size_t it = 0; it < iter_max; ++it) {
    const double phim = vmath::upow(phi, m);
    const double dphi =
        (phi * (phim - 1) - 1) / (static_cast<double>(m + 1) * phim - 1);
    phi -= dphi;
    if (std::abs(dphi) < 2 * std::numeric_limits<double>::epsilon()) {
      break;
    }
  }
  return phi;
}
}  // namespace internal

/**
 * @brief Generates a sequence of points using an additive recurrence formula.
 *
 * @tparam M The dimension of each point in the generated sequence.
 * @param n0 The starting index for the sequence.
 * @param n1 The ending index (exclusive) for the sequence.
 * @return A vector of points, where each point is represented as an array of
 * size `M`.
 *
 * @details
 * The function generates a sequence of points using an additive recurrence
 * formula, based on the reciprocal of \f$ \phi_m \f$, the root of the equation \f$
 * x^{m+1} = x + 1 \f$.
 *
 * For each dimension \f$ m \f$, the recurrence formula is:
 * \f[
 * \text{pt}[m] = \text{fmod}(0.5 + \phi_m^{-1} \cdot i, 1.0)
 * \f]
 * where \f$ i \f$ is the sequence index and \f$ \phi_m^{-1} \f$ is the inverse of
 * \f$ \phi_m \f$.
 *
 * See:
 * https://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/
 *
 * @note If \f$ M \f$ is large, the computation of \f$ \phi_m^{-1} \f$ may become
 * inaccurate as \f$ \phi \f$ approaches 1.
 */
template <std::size_t M>
std::vector<std::array<double, M>> additiveRecurrence(
    std::size_t n0, std::size_t n1) {
  std::array<double, M> phi_inv_Md;
  // if M is large this is not accurate since phi approaches 1
  phi_inv_Md[0] = 1.0 / internal::computePhiM(M);
  for (std::size_t m = 1; m < M; ++m) {
    phi_inv_Md[m] = phi_inv_Md[m - 1] * phi_inv_Md[0];
  }
  std::vector<std::array<double, M>> pts;
  for (std::size_t i = n0; i < n1; ++i) {
    std::array<double, M> pt;
    for (std::size_t m = 0; m < M; ++m) {
      pt[m] = std::fmod((0.5 + phi_inv_Md[m] * i), 1.0);
    }
    pts.push_back(pt);
  }
  return pts;
}

}  // namespace random
}  // namespace vulpes

#endif  // VULPES_UTILS_RANDOM_ADDITIVE_RECURRENCE_HPP_
