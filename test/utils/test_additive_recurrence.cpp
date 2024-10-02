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

#include "vulpes/utils/random/additive_recurrence.hpp"

namespace vulpes {
namespace random {
TEST(SobolTest, Test) {
  int n = 1000;
  //const auto h_seq = hammersleySequence<2>(0, n, 1000 * n);
  const auto r_seq = additiveRecurrence<2>(0, n);

  // std::cout << "# " << n << " " << std::endl;
  // for (int i = 0; i < n; ++i) {
  //   std::cout << h_seq[i][0] << "," << h_seq[i][1] << "\n";
  // }

  std::cout << "# " << n << " " << std::endl;
  for (int i = 0; i < n; ++i) {
    std::cout << r_seq[i][0] << "," << r_seq[i][1] << "\n";
  }
}

}  // namespace random
}  // namespace vulpes
