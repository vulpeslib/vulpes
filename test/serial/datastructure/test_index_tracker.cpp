// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <algorithm>
#include <vector>

#include "vulpes/datastructure/index_tracker.hpp"

namespace vulpes {
namespace datastructure {

template <typename T>
void ExpectVectorsHaveSameElements(std::vector<T> vec1, std::vector<T> vec2) {
  std::sort(vec1.begin(), vec1.end());
  std::sort(vec2.begin(), vec2.end());
  EXPECT_EQ(vec1, vec2);
}

TEST(IndexTrackerTest, ConstructorAndBasicAccess) {
  std::vector<int> input = {1, 2, 3, 2, 1};
  IndexTracker<size_t> tracker(input);

  ASSERT_EQ(tracker.size(), input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    EXPECT_EQ(tracker[i], static_cast<std::size_t>(input[i]));
  }
}

TEST(IndexTrackerTest, IndicesOf) {
  std::vector<int> input = {0, 1, 0, 1, 2};
  IndexTracker<size_t> tracker(input);

  std::vector<std::size_t> indices0 = tracker.indicesOf(0);
  EXPECT_EQ(indices0, std::vector<std::size_t>({0, 2}));

  std::vector<std::size_t> indices1 = tracker.indicesOf(1);
  EXPECT_EQ(indices1, std::vector<std::size_t>({1, 3}));

  std::vector<std::size_t> indices2 = tracker.indicesOf(2);
  EXPECT_EQ(indices2, std::vector<std::size_t>({4}));

  std::vector<std::size_t> indicesInvalid = tracker.indicesOf(5);
  EXPECT_TRUE(indicesInvalid.empty());
}

TEST(IndexTrackerTest, UpdateValue) {
  std::vector<int> input = {1, 2, 3};
  input.resize(4, 0);
  IndexTracker<size_t> tracker(input);

  tracker[0] = 3;

  std::vector<std::size_t> indices3 = tracker.indicesOf(3);
  EXPECT_EQ(indices3, std::vector<std::size_t>({0, 2}));

  std::vector<std::size_t> indices1 = tracker.indicesOf(1);
  EXPECT_TRUE(indices1.empty());
}

TEST(IndexTrackerTest, ReferenceAssignment) {
  std::vector<int> input = {5, 6, 7};
  input.resize(8, 0);
  IndexTracker<size_t> tracker(input);

  tracker[1] = tracker[2];

  EXPECT_EQ(tracker[1], tracker[2]);
  std::vector<std::size_t> indices7 = tracker.indicesOf(7);
  EXPECT_EQ(indices7, std::vector<std::size_t>({1, 2}));
}

TEST(IndexTrackerTest, ForEachIndex) {
  std::vector<int> input = {4, 5, 4, 6};
  input.resize(7, 0);
  IndexTracker<size_t> tracker(input);

  std::vector<std::size_t> collected;
  tracker.forEachIndex(4, [&](std::size_t i) { collected.push_back(i); });
  EXPECT_EQ(collected, std::vector<std::size_t>({2, 0}));
}

TEST(IndexTrackerTest, EdgeCases) {
  std::vector<int> input = {0};
  IndexTracker<size_t> tracker(input);

  EXPECT_EQ(tracker.size(), 1u);
  EXPECT_EQ(tracker[0], 0u);

  tracker[0] = 0;
  EXPECT_EQ(tracker[0], 0u);
  std::vector<std::size_t> indices = tracker.indicesOf(0);
  EXPECT_EQ(indices, std::vector<std::size_t>({0}));

  std::vector<std::size_t> empty = tracker.indicesOf(1);
  EXPECT_TRUE(empty.empty());
}

TEST(ConstructorTest, HandlesEmptyVector) {
  std::vector<int> initial_data;
  IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker.size(), 0);
  EXPECT_TRUE(tracker.indicesOf(0).empty());
  EXPECT_TRUE(tracker.indicesOf(5).empty());
}

TEST(ConstructorTest, HandlesBasicVector) {
  std::vector<std::size_t> initial_data = {0, 1, 2, 0, 1, 3};
  IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker.size(), 6);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 3});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1, 4});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2});
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {5});
  EXPECT_TRUE(tracker.indicesOf(4).empty());  // Value not present
  EXPECT_TRUE(tracker.indicesOf(5).empty());  // Value not present
}

TEST(ConstructorTest, HandlesVectorWithAllSameValues) {
  std::vector<int> initial_data = {3, 3, 3, 3};
  IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker.size(), 4);
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {0, 1, 2, 3});
  EXPECT_TRUE(tracker.indicesOf(0).empty());
  EXPECT_TRUE(tracker.indicesOf(1).empty());
  EXPECT_TRUE(tracker.indicesOf(2).empty());
}

TEST(ConstructorTest, HandlesDifferentIntegralTypeConstructor) {
  std::vector<uint8_t> initial_data = {0, 1, 0};
  IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker.size(), 3);
  EXPECT_EQ(tracker[0], 0);
  EXPECT_EQ(tracker[1], 1);
  EXPECT_EQ(tracker[2], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 2});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1});
}

TEST(AccessAndQueryTest, ConstOperatorBrackets) {
  const std::vector<std::size_t> initial_data = {5, 4, 3, 2, 1, 0};
  const IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker.size(), 6);
  for (std::size_t i = 0; i < tracker.size(); ++i) {
    EXPECT_EQ(tracker[i], 5 - i);
  }
}

TEST(AccessAndQueryTest, SizeIsCorrect) {
  std::vector<int> data1 = {};
  IndexTracker<size_t> tracker1(data1);
  EXPECT_EQ(tracker1.size(), 0);

  std::vector<int> data2 = {1, 2, 3};
  data2.resize(4, 0);
  IndexTracker<size_t> tracker2(data2);
  EXPECT_EQ(tracker2.size(), data2.size());
}

TEST(AccessAndQueryTest, IndicesOfValueOutOfRange) {
  std::vector<std::size_t> initial_data = {0, 1, 2};
  IndexTracker<size_t> tracker(initial_data);

  // m_V is 3, so querying for 3 or more should yield empty vector
  EXPECT_TRUE(tracker.indicesOf(3).empty());
  EXPECT_TRUE(tracker.indicesOf(100).empty());
}

TEST(AccessAndQueryTest, ForEachIndexCorrectness) {
  std::vector<std::size_t> initial_data = {0, 1, 0, 2, 0, 3};
  IndexTracker<size_t> tracker(initial_data);

  std::vector<std::size_t> found_indices;
  tracker.forEachIndex(0, [&](std::size_t i) { found_indices.push_back(i); });

  ExpectVectorsHaveSameElements(found_indices, {0, 2, 4});
}

TEST(AccessAndQueryTest, ForEachIndexOnEmptyList) {
  std::vector<std::size_t> initial_data = {0, 1, 2};
  IndexTracker<size_t> tracker(initial_data);

  bool callback_called = false;
  tracker.forEachIndex(3, [&](std::size_t) {  // Value 3 is not present
    callback_called = true;
  });

  EXPECT_FALSE(callback_called);
}

TEST(UpdateTest, SingleUpdate) {
  std::vector<std::size_t> initial_data = {0, 1, 0, 2};
  IndexTracker<size_t> tracker(initial_data);

  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 2});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1});

  // Perform update: tracker[0] = 1
  tracker[0] = 1;

  EXPECT_EQ(tracker[0], 1);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {2});  // Index 0 removed
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {0, 1});  // Index 0 added
}

TEST(UpdateTest, UpdateToSameValue) {
  std::vector<std::size_t> initial_data = {0, 1, 0, 2};
  IndexTracker<size_t> tracker(initial_data);

  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 2});

  // Update to the same value
  tracker[0] = 0;

  // State should be unchanged
  EXPECT_EQ(tracker[0], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 2});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1});
}

TEST(UpdateTest, MultipleUpdates) {
  std::vector<std::size_t> initial_data = {0, 0, 0, 0};
  IndexTracker<size_t> tracker(initial_data);

  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 1, 2, 3});
  EXPECT_TRUE(tracker.indicesOf(1).empty());
  EXPECT_TRUE(tracker.indicesOf(2).empty());

  // 1. tracker[0] = 1
  tracker[0] = 1;
  EXPECT_EQ(tracker[0], 1);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {1, 2, 3});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {0});

  // 2. tracker[2] = 1
  tracker[2] = 1;
  EXPECT_EQ(tracker[2], 1);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {1, 3});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {0, 2});

  // 3. tracker[0] = 0
  tracker[0] = 0;
  EXPECT_EQ(tracker[0], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 1, 3});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {2});
}

TEST(UpdateTest, UpdateMakesListEmpty) {
  std::vector<std::size_t> initial_data = {0, 1, 2};
  IndexTracker<size_t> tracker(initial_data);

  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1});

  // Update the only element with value 1
  tracker[1] = 2;

  EXPECT_TRUE(tracker.indicesOf(1).empty());
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {1, 2});
}

TEST(UpdateTest, UpdateViaProxyAssignment) {
  std::vector<std::size_t> initial_data = {0, 1, 2};
  IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker[0], 0);
  EXPECT_EQ(tracker[2], 2);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2});

  // tracker[0] = tracker[2] is equivalent to tracker[0] = 2
  tracker[0] = tracker[2];

  EXPECT_EQ(tracker[0], 2);
  EXPECT_TRUE(tracker.indicesOf(0).empty());
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {0, 2});
}

TEST(UpdateTest, SequentialUpdatesOnSameIndex) {
  std::vector<std::size_t> initial_data = {0, 1, 2, 3};
  IndexTracker<size_t> tracker(initial_data);

  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2});
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {3});

  tracker[0] = 1;
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {0, 1});

  tracker[0] = 2;
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {0, 2});

  tracker[0] = 3;
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2});
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {0, 3});

  tracker[0] = 0;
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {3});
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0});
}

TEST(CornerCaseTest, HandlesSizeOneVector) {
  std::vector<std::size_t> initial_data = {0};
  IndexTracker<size_t> tracker(initial_data);

  EXPECT_EQ(tracker.size(), 1);
  EXPECT_EQ(tracker[0], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0});

  // Update is not possible as m_V = 1, so only value 0 is valid.
  // The following would (and should) fail an assertion:
  // tracker[0] = 1;

  // Update to the same value should work fine
  tracker[0] = 0;
  EXPECT_EQ(tracker[0], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0});
}

TEST(CornerCaseTest, LargeVectorTest) {
  constexpr std::size_t N = 1000;
  std::vector<std::size_t> initial_data(N);
  // Fill with values 0, 1, 2, 3, 0, 1, 2, 3, ...
  for (std::size_t i = 0; i < N; ++i) {
    initial_data[i] = i % 4;
  }

  IndexTracker<size_t> tracker(initial_data);
  EXPECT_EQ(tracker.size(), N);

  // Check initial state
#ifndef INDEX_TRACKER_AS_VECTOR
  {
    auto indices_of_2 = tracker.indicesOf(2, false);
    EXPECT_EQ(indices_of_2.size(), N / 4);
    EXPECT_EQ(indices_of_2[0], N - 2);
    EXPECT_EQ(indices_of_2.back(), 2);
  }
#endif

  {
    auto indices_of_2 = tracker.indicesOf(2);
    EXPECT_EQ(indices_of_2.size(), N / 4);
    EXPECT_EQ(indices_of_2[0], 2);
    EXPECT_EQ(indices_of_2.back(), N - 2);
  }

  // Update one value
  tracker[2] = 3;  // Was 2, now 3

  // Re-check
  auto indices_of_2 = tracker.indicesOf(2);
  auto indices_of_3 = tracker.indicesOf(3);

  EXPECT_EQ(indices_of_2.size(), (N / 4) - 1);
  EXPECT_EQ(indices_of_3.size(), (N / 4) + 1);

  // Check that 2 is no longer in indicesOf(2)
  for (std::size_t idx : indices_of_2) {
    ASSERT_NE(idx, 2);
  }
  // Check that 2 is now in indicesOf(3)
  EXPECT_NE(
      std::find(indices_of_3.begin(), indices_of_3.end(), 2),
      indices_of_3.end());
}

TEST(UpdateTest, MultipleInterleavedUpdatesOnLongerVector) {
  std::vector<std::size_t> initial_data = {0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 0, 1};
  IndexTracker<size_t> tracker(initial_data);

  // Initial state check
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 3, 10});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1, 4, 11});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2, 5});
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {6, 8});
  ExpectVectorsHaveSameElements(tracker.indicesOf(4), {7, 9});

  // --- Update 1 ---
  tracker[0] = 4;  // Move from group 0 to 4
  EXPECT_EQ(tracker[0], 4);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {3, 10});
  ExpectVectorsHaveSameElements(tracker.indicesOf(4), {0, 7, 9});

  // --- Update 2 ---
  tracker[11] = 0;  // Move from group 1 to 0
  EXPECT_EQ(tracker[11], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1, 4});
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {3, 10, 11});

  // --- Update 3 ---
  tracker[3] = 2;  // Move from group 0 to 2
  EXPECT_EQ(tracker[3], 2);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {10, 11});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2, 3, 5});

  // --- Update 4 ---
  tracker[7] = 1;  // Move from group 4 to 1
  EXPECT_EQ(tracker[7], 1);
  ExpectVectorsHaveSameElements(tracker.indicesOf(4), {0, 9});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1, 4, 7});

  // Final state verification
  EXPECT_EQ(tracker[0], 4);
  EXPECT_EQ(tracker[11], 0);
  EXPECT_EQ(tracker[3], 2);
  EXPECT_EQ(tracker[7], 1);
}

TEST(UpdateTest, ChainReactionStyleUpdates) {
  std::vector<std::size_t> initial_data = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4};
  IndexTracker<size_t> tracker(initial_data);

  // Initial state check
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {0, 5});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {1, 6});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {2, 7});

  // --- Update 1: tracker[0] becomes 1 ---
  tracker[0] =
      tracker[1];  // Set tracker[0] to value of tracker[1] (which is 1)
  EXPECT_EQ(tracker[0], 1);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {5});
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {0, 1, 6});

  // --- Update 2: tracker[1] becomes 2 ---
  tracker[1] =
      tracker[2];  // Set tracker[1] to value of tracker[2] (which is 2)
  EXPECT_EQ(tracker[1], 2);
  ExpectVectorsHaveSameElements(tracker.indicesOf(1), {0, 6});
  ExpectVectorsHaveSameElements(tracker.indicesOf(2), {1, 2, 7});

  // --- Update 3: Make group 0 empty ---
  tracker[5] = 3;  // Move the last 0 to group 3
  EXPECT_EQ(tracker[5], 3);
  EXPECT_TRUE(tracker.indicesOf(0).empty());
  ExpectVectorsHaveSameElements(tracker.indicesOf(3), {3, 5, 8});

  // --- Update 4: Move an element back to group 0 ---
  tracker[9] = 0;  // Move from group 4 to 0
  EXPECT_EQ(tracker[9], 0);
  ExpectVectorsHaveSameElements(tracker.indicesOf(0), {9});
  ExpectVectorsHaveSameElements(tracker.indicesOf(4), {4});
}

}  // namespace datastructure
}  // namespace vulpes
