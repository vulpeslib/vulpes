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

#include "vulpes/datastructure/crs_map.hpp"

namespace vulpes {
namespace datastructure {

using data_t = double;
using index_t = uint32_t;

template <typename T>
class DatastuctureTest : public testing::Test {
 public:
  using DatastuctureTestType = T;
};

using CrsMapUncompressedTypes =
    ::testing::Types<CrsMapUncompressed<data_t, 0>,
                     CrsMapUncompressed<data_t, 1>,
                     CrsMapUncompressed<data_t, 16>>;

TYPED_TEST_SUITE(DatastuctureTest, CrsMapUncompressedTypes);

TYPED_TEST(DatastuctureTest, CrsMap) {
  using DatastuctureTestType = typename TestFixture::DatastuctureTestType;
  DatastuctureTestType map_uncompressed;
  map_uncompressed.getRow(0).push_back(1.0);
  map_uncompressed.getRow(0).push_back(3.0);
  map_uncompressed.getRow(0).push_back(0.5);
  map_uncompressed.getRow(7).push_back(1.5);
  map_uncompressed.getRow(7).push_back(4.0);
  map_uncompressed.getRow(7).push_back(2.0);
  map_uncompressed.getRow(1).push_back(0.1);
  map_uncompressed.getRow(1).push_back(0.2);

  const CrsMap<data_t, index_t> map =
      map_uncompressed.template compress<index_t>();
  EXPECT_EQ(map.getRow(0)[0], 1.0);
  EXPECT_EQ(map.getRow(0)[1], 3.0);
  EXPECT_EQ(map.getRow(0)[2], 0.5);
  EXPECT_EQ(map.getRow(7)[0], 1.5);
  EXPECT_EQ(map.getRow(7)[1], 4.0);
  EXPECT_EQ(map.getRow(7)[2], 2.0);
  EXPECT_EQ(map.getRow(1)[0], 0.1);
  EXPECT_EQ(map.getRow(1)[1], 0.2);

  EXPECT_EQ((map(0, 0)), 1.0);
  EXPECT_EQ((map(0, 1)), 3.0);
  EXPECT_EQ((map(0, 2)), 0.5);
  EXPECT_EQ((map(7, 0)), 1.5);
  EXPECT_EQ((map(7, 1)), 4.0);
  EXPECT_EQ((map(7, 2)), 2.0);
  EXPECT_EQ((map(1, 0)), 0.1);
  EXPECT_EQ((map(1, 1)), 0.2);

  EXPECT_EQ(map.getRow(0).size(), 3);
  EXPECT_EQ(map.getRow(1).size(), 2);
  EXPECT_EQ(map.getRow(2).size(), 0);
  EXPECT_EQ(map.getRow(7).size(), 3);
}

TEST(DatastuctureTest, SmallVectorStaticInit) {
  SmallVector<int32_t, 4> vector = {1, 2, 3};
  vector.push_back(4);
  vector.push_back(5);
  EXPECT_EQ(vector[0], 1);
  EXPECT_EQ(vector[1], 2);
  EXPECT_EQ(vector[2], 3);
  EXPECT_EQ(vector[3], 4);
  EXPECT_EQ(vector[4], 5);
}

TEST(DatastuctureTest, SmallVectorDynamicInit) {
  SmallVector<int32_t, 4> vector = {1, 2, 3, 4, 5};
  EXPECT_EQ(vector[0], 1);
  EXPECT_EQ(vector[1], 2);
  EXPECT_EQ(vector[2], 3);
  EXPECT_EQ(vector[3], 4);
  EXPECT_EQ(vector[4], 5);
}

}  // namespace datastructure
}  // namespace vulpes
