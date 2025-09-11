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

#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

#include <vulpes/polynomials/monomial.hpp>

// User-defined dimension for the monomial array
constexpr std::size_t Dim = 3;
using MonoCoefType = std::size_t;

// Timing utility
using Clock = std::chrono::high_resolution_clock;
using Duration = std::chrono::duration<double, std::nano>;

int main() {
  // Parameters to test
  std::vector<std::size_t> nValues;
  if constexpr (Dim == 2) {
    nValues = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55};
  } else {
    nValues = {1, 4, 10, 20, 35, 56, 84, 120, 165, 220};
  }
  std::vector<std::size_t> accessCounts = {100000000};

  std::mt19937_64 rng(12345);

  std::cout << "Scenario, n, accesses, time_ms" << std::endl;

  for (auto nMax : nValues) {
    // Prepare cache up to nMax
    std::vector<std::array<MonoCoefType, Dim>> cache(nMax + 1);
    for (std::size_t i = 0; i <= nMax; ++i) {
      cache[i] = vulpes::monomial::getMonomial<Dim, MonoCoefType>(i);
    }

    for (auto accesses : accessCounts) {
      // Sequential access, cached
      {
        auto start = Clock::now();
        std::array<MonoCoefType, Dim> tmp = {0};
        for (std::size_t i = 0; i < accesses; ++i) {
          auto m = cache[i % (nMax + 1)];
          for (std::size_t d = 0; d < Dim; ++d) {
            tmp[d] += m[d];
          }
        }
        MonoCoefType sum = 0;
        for (std::size_t d = 0; d < Dim; ++d) {
          sum += tmp[d];
        }
        auto end = Clock::now();
        Duration d = end - start;
        std::cout << "Cached Seq," << nMax << "," << accesses << ","
                  << d.count() / 1e6 << " " << sum << std::endl;
      }

      // Sequential access, computed on the fly
      {
        auto start = Clock::now();
        std::array<MonoCoefType, Dim> tmp = {0};
        for (std::size_t i = 0; i < accesses; ++i) {
          auto m =
              vulpes::monomial::getMonomial<Dim, MonoCoefType>(i % (nMax + 1));
          for (std::size_t d = 0; d < Dim; ++d) {
            tmp[d] += m[d];
          }
        }
        MonoCoefType sum = 0;
        for (std::size_t d = 0; d < Dim; ++d) {
          sum += tmp[d];
        }
        auto end = Clock::now();
        Duration d = end - start;
        std::cout << "Compute Seq," << nMax << "," << accesses << ","
                  << d.count() / 1e6 << " " << sum << std::endl;
      }

      // Prepare random indices
      std::vector<std::size_t> indices(accesses);
      std::uniform_int_distribution<std::size_t> dist(0, nMax);
      for (std::size_t i = 0; i < accesses; ++i) {
        indices[i] = dist(rng);
      }

      // Random access, cached
      {
        auto start = Clock::now();
        std::array<MonoCoefType, Dim> tmp = {0};
        for (auto idx : indices) {
          auto m = cache[idx];
          for (std::size_t d = 0; d < Dim; ++d) {
            tmp[d] += m[d];
          }
        }
        MonoCoefType sum = 0;
        for (std::size_t d = 0; d < Dim; ++d) {
          sum += tmp[d];
        }
        auto end = Clock::now();
        Duration d = end - start;
        std::cout << "Cached Rand," << nMax << "," << accesses << ","
                  << d.count() / 1e6 << " " << sum << std::endl;
      }

      // Random access, computed on the fly
      {
        auto start = Clock::now();
        std::array<MonoCoefType, Dim> tmp = {0};
        for (auto idx : indices) {
          auto m = vulpes::monomial::getMonomial<Dim, MonoCoefType>(idx);
          for (std::size_t d = 0; d < Dim; ++d) {
            tmp[d] += m[d];
          }
        }
        MonoCoefType sum = 0;
        for (std::size_t d = 0; d < Dim; ++d) {
          sum += tmp[d];
        }
        auto end = Clock::now();
        Duration d = end - start;
        std::cout << "Compute Rand," << nMax << "," << accesses << ","
                  << d.count() / 1e6 << " " << sum << std::endl;
      }
    }
  }

  return 0;
}
