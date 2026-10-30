// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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

// Author: Pedro Peixoto <ppeixoto@usp.br>

// extractComponent into an existing vector: component f of a blocked vector
// (entries i * n_fields + f), from a blocked vector without a block size.

#include <gtest/gtest.h>

#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {

TEST(VectorBlockUtils, ExtractComponent) {
  constexpr PetscInt n = 4;
  constexpr PetscInt n_fields = 3;
  la::Vector blocked({n * n_fields, n * n_fields});
  for (PetscInt k = 0; k < n * n_fields; ++k) {
    blocked.setValue(k, 10.0 * k);
  }
  blocked.compress();

  la::Vector comp({n, n});
  for (PetscInt f = 0; f < n_fields; ++f) {
    la::extractComponent(blocked, f, comp);
    for (PetscInt i = 0; i < n; ++i) {
      EXPECT_EQ(comp.getValue(i), 10.0 * (i * n_fields + f))
          << "field " << f << " entry " << i;
    }
  }
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(&argc, &argv);
  return RUN_ALL_TESTS();
}
