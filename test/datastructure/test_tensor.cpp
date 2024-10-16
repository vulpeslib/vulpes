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

#include <cstdint>
#include <unordered_set>

#include "vulpes/datastructure/tensor.hpp"

namespace vulpes {
namespace datastructure {

using data_t = double;
using index_t = uint32_t;

// expose protected methods of `TriMatrixTest` to test
template <bool Triangular, bool Tensor>
class TriMatrixTest : public TriMatrix<Triangular, Tensor, data_t, index_t> {
 public:
  using TriMatrix<Triangular, Tensor, data_t, index_t>::TriMatrix;
  index_t ij_(index_t i, index_t j) const { return this->ij(i, j); }
  index_t ijk_(index_t i, index_t j, index_t k) const {
    return this->ijk(i, j, k);
  }
  const auto& data() const { return this->m_data; }
};

TEST(DatastuctureTest, TriMatrixTriangularTensor) {
  constexpr index_t tri_size = 3;
  constexpr index_t tensor_size = 4;
  const TriMatrixTest<true, true> tri_matrix(tri_size, tensor_size);

  // check default initialization
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_EQ(tri_matrix.data()[i], data_t());
  }

  // check range
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      if (i + j >= tri_size) {
        continue;
      }
      for (index_t k = 0; k < tensor_size; ++k) {
        const index_t flat_idx = tri_matrix.ijk_(i, j, k);
        ASSERT_LT(flat_idx, tri_matrix.data().size());
        const auto it = flat_indices.find(flat_idx);
        ASSERT_TRUE(it == flat_indices.cend());
        flat_indices.insert(flat_idx);
      }
    }
  }

  // memory is coalescent
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

TEST(DatastuctureTest, TriMatrixSquareTensor) {
  constexpr index_t tri_size = 3;
  constexpr index_t tensor_size = 4;
  const TriMatrixTest<false, true> tri_matrix(tri_size, tensor_size);

  // check default initialization
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_EQ(tri_matrix.data()[i], data_t());
  }

  // check range
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      for (index_t k = 0; k < tensor_size; ++k) {
        const index_t flat_idx = tri_matrix.ijk_(i, j, k);
        ASSERT_LT(flat_idx, tri_matrix.data().size());
        const auto it = flat_indices.find(flat_idx);
        ASSERT_TRUE(it == flat_indices.cend());
        flat_indices.insert(flat_idx);
      }
    }
  }

  // memory is coalescent
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

TEST(DatastuctureTest, TriMatrixTriangularFlat) {
  constexpr index_t tri_size = 3;
  const TriMatrixTest<true, false> tri_matrix(tri_size);

  // check default initialization
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_EQ(tri_matrix.data()[i], data_t());
  }

  // check range
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      if (i + j >= tri_size) {
        continue;
      }
      const index_t flat_idx = tri_matrix.ij_(i, j);
      ASSERT_LT(flat_idx, tri_matrix.data().size());
      const auto it = flat_indices.find(flat_idx);
      ASSERT_TRUE(it == flat_indices.cend());
      flat_indices.insert(flat_idx);
    }
  }

  // memory is coalescent
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

TEST(DatastuctureTest, TriMatrixSquareFlat) {
  constexpr index_t tri_size = 3;
  const TriMatrixTest<false, false> tri_matrix(tri_size);

  // check default initialization
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_EQ(tri_matrix.data()[i], data_t());
  }

  // check range
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      const index_t flat_idx = tri_matrix.ij_(i, j);
      ASSERT_LT(flat_idx, tri_matrix.data().size());
      const auto it = flat_indices.find(flat_idx);
      ASSERT_TRUE(it == flat_indices.cend());
      flat_indices.insert(flat_idx);
    }
  }

  // memory is coalescent
  for (index_t i = 0; i < tri_matrix.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

//////////////////////////////////////////////////////////////////////////////

// Expose protected methods of TetraTensor to test
template <bool Triangular, bool Tensor>
class TetraTensorTest
    : public TetraTensor<Triangular, Tensor, data_t, index_t> {
 public:
  using TetraTensor<Triangular, Tensor, data_t, index_t>::TetraTensor;
  index_t ijk_(index_t i, index_t j, index_t k) const {
    return this->ijk(i, j, k);
  }
  index_t ijkl_(index_t i, index_t j, index_t k, index_t l) const {
    return this->ijkl(i, j, k, l);
  }
  const auto& data() const { return this->m_data; }
};

TEST(DatastuctureTest, TetraTensorTriangularTensor) {
  constexpr index_t tri_size = 3;
  constexpr index_t tensor_size = 4;
  const TetraTensorTest<true, true> tetra_tensor(tri_size, tensor_size);

  // Check default initialization
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_EQ(tetra_tensor.data()[i], data_t());
  }

  // Check range and ensure unique flat indices
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      for (index_t k = 0; k < tri_size; ++k) {
        if (i + j + k >= tri_size) {
          continue;
        }
        for (index_t l = 0; l < tensor_size; ++l) {
          const index_t flat_idx = tetra_tensor.ijkl_(i, j, k, l);
          ASSERT_LT(flat_idx, tetra_tensor.data().size());
          const auto it = flat_indices.find(flat_idx);
          ASSERT_TRUE(it == flat_indices.cend());
          flat_indices.insert(flat_idx);
        }
      }
    }
  }

  // Check memory coalescence
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

TEST(DatastuctureTest, TetraTensorSquareTensor) {
  constexpr index_t tri_size = 3;
  constexpr index_t tensor_size = 4;
  const TetraTensorTest<false, true> tetra_tensor(tri_size, tensor_size);

  // Check default initialization
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_EQ(tetra_tensor.data()[i], data_t());
  }

  // Check range and ensure unique flat indices
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      for (index_t k = 0; k < tri_size; ++k) {
        for (index_t l = 0; l < tensor_size; ++l) {
          const index_t flat_idx = tetra_tensor.ijkl_(i, j, k, l);
          ASSERT_LT(flat_idx, tetra_tensor.data().size());
          const auto it = flat_indices.find(flat_idx);
          ASSERT_TRUE(it == flat_indices.cend());
          flat_indices.insert(flat_idx);
        }
      }
    }
  }

  // Check memory coalescence
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

TEST(DatastuctureTest, TetraTensorTriangularFlat) {
  constexpr index_t tri_size = 3;
  const TetraTensorTest<true, false> tetra_tensor(tri_size);

  // Check default initialization
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_EQ(tetra_tensor.data()[i], data_t());
  }

  // Check range and ensure unique flat indices
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      for (index_t k = 0; k < tri_size; ++k) {
        if (i + j + k >= tri_size) {
          continue;
        }
        const index_t flat_idx = tetra_tensor.ijk_(i, j, k);
        ASSERT_LT(flat_idx, tetra_tensor.data().size());
        const auto it = flat_indices.find(flat_idx);
        ASSERT_TRUE(it == flat_indices.cend());
        flat_indices.insert(flat_idx);
      }
    }
  }

  // Check memory coalescence
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

TEST(DatastuctureTest, TetraTensorSquareFlat) {
  constexpr index_t tri_size = 3;
  const TetraTensorTest<false, false> tetra_tensor(tri_size);

  // Check default initialization
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_EQ(tetra_tensor.data()[i], data_t());
  }

  // Check range and ensure unique flat indices
  std::unordered_set<index_t> flat_indices;
  for (index_t i = 0; i < tri_size; ++i) {
    for (index_t j = 0; j < tri_size; ++j) {
      for (index_t k = 0; k < tri_size; ++k) {
        const index_t flat_idx = tetra_tensor.ijk_(i, j, k);
        ASSERT_LT(flat_idx, tetra_tensor.data().size());
        const auto it = flat_indices.find(flat_idx);
        ASSERT_TRUE(it == flat_indices.cend());
        flat_indices.insert(flat_idx);
      }
    }
  }

  // Check memory coalescence
  for (index_t i = 0; i < tetra_tensor.data().size(); ++i) {
    ASSERT_TRUE(flat_indices.contains(i));
  }
}

//////////////////////////////////////////////////////////////////////////////

}  // namespace datastructure
}  // namespace vulpes
