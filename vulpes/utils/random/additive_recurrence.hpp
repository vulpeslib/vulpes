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

#ifndef VULPES_UTILS_RANDOM_ADDITIVE_RECURRENCE_HPP_
#define VULPES_UTILS_RANDOM_ADDITIVE_RECURRENCE_HPP_

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <random>

#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace random {

namespace {
// solve x^(m+1) = x + 1 with newtons method
double computePhiM(std::size_t m) {
  double phi = 1.0;
  constexpr std::size_t iter_max = 30;
  for (std::size_t it = 0; it < iter_max; ++it) {
    const double phim = vmath::upow(phi, m);
    const double dphi = (phi * (phim - 1) - 1) / ((m + 1) * phim - 1);
    phi -= dphi;
    if (std::abs(dphi) < 2 * std::numeric_limits<double>::epsilon()) {
      break;
    }
  }
  return phi;
}
}  // namespace

template <std::size_t M>
std::vector<std::array<double, M>> additiveRecurrence(std::size_t n0,
                                                      std::size_t n1) {
  std::array<double, M> phi_inv_Md;
  // if M is large this is not accurate since phi approaches 1
  phi_inv_Md[0] = 1.0 / computePhiM(M);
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