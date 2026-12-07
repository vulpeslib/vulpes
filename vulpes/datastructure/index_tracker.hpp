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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_DATASTRUCTURE_INDEX_TRACKER_HPP_
#define VULPES_DATASTRUCTURE_INDEX_TRACKER_HPP_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace vulpes {
namespace datastructure {

// linked list approach shows a reduction of computational cost of ~20% when
// using agglomeration methods based on recursive bisection
#ifndef INDEX_TRACKER_AS_VECTOR

/**
 * @class IndexTracker
 * @brief A class that uses a linked list to keep track of all the indices of a
 * vector that are equal to a certain value. The values are expected to be
 * lower than the size N of the vector (larger values grow the list heads).
 */
template <typename IndexType>
class IndexTracker {
 public:
  /**
   * @brief Sentinel value used to indicate 'not found'.
   */
  static constexpr IndexType npos = static_cast<IndexType>(-1);

  /**
   * @class Reference
   * @brief Proxy reference type for element access with automatic index
   * tracking update.
   */
  class Reference {
   public:
    Reference(IndexTracker& tracker, IndexType idx);

    /** @brief Implicit conversion to IndexType for reading value. */
    operator IndexType() const;

    /** @brief Assignment from new value triggers internal update logic. */
    Reference& operator=(IndexType new_v);

    /** @brief Assignment from another Reference. */
    Reference& operator=(const Reference& other);

   private:
    IndexTracker& m_tracker;
    IndexType m_idx;
  };

  /**
   * @brief Constructor from any integral vector. Values are cast to
   * IndexType.
   * @tparam U integral type
   * @param vec input vector
   */
  template <typename U>
  explicit IndexTracker(const std::vector<U>& vec) {
    static_assert(
        std::is_integral<U>::value, "Constructor requires integral vector");
    m_N = vec.size();
    m_V = m_N;
    m_data.reserve(m_N);
    for (U v : vec) {
      assert(v >= 0);
      m_data.push_back(static_cast<IndexType>(v));
      m_V = std::max(m_V, static_cast<IndexType>(v) + 1);
    }

    m_head.assign(m_V, npos);
    m_next.assign(m_N, npos);
    m_prev.assign(m_N, npos);

    for (IndexType i = 0; i < m_N; ++i) {
      IndexType v = m_data[i];
      assert(v < m_V);
      m_next[i] = m_head[v];
      m_prev[i] = npos;
      if (m_head[v] != npos) {
        m_prev[m_head[v]] = i;
      }
      m_head[v] = i;
    }
  }

  /** @brief Returns a proxy reference to an element at index i. */
  Reference operator[](IndexType i);

  /** @brief Const access to element at index i. */
  IndexType operator[](IndexType i) const;

  /**
   * @brief Returns a vector of all indices whose value equals v.
   *
   * @param v the value to search for
   * @param sorted whether to sort the values in the output array.
   * @return vector of indices
   */
  std::vector<IndexType> indicesOf(IndexType v, bool sorted = true) const;

  /**
   * @brief Applies a callback to each index that maps to the given value.
   * @tparam F Callable object
   * @param v value to iterate over
   * @param f callback accepting index
   */
  template <typename F>
  void forEachIndex(IndexType v, F f) const {
    if (v >= m_V) {
      return;
    }
    for (IndexType i = m_head[v]; i != npos; i = m_next[i]) {
      f(i);
    }
  }

  /** @brief Returns the number of tracked elements. */
  IndexType size() const { return m_N; }

  /** @brief Returns a const reference to the underlying data. */
  const std::vector<IndexType>& getValues() const { return m_data; };

 private:
  friend class Reference;

  void updateIndex(IndexType i, IndexType new_v);

  std::vector<IndexType> m_data;
  IndexType m_N{};
  IndexType m_V{};
  std::vector<IndexType> m_head;
  std::vector<IndexType> m_next;
  std::vector<IndexType> m_prev;
};

#else

template <typename IndexType>
class IndexTracker {
 public:
  template <typename U>
  explicit IndexTracker(const std::vector<U>& data) {
    if constexpr (std::is_same_v<U, IndexType>) {
      m_data = data;
    } else {
      m_data.reserve(data.size());
      for (U u : data) {
        m_data.push_back(static_cast<IndexType>(u));
      }
    }
  }

  const auto& operator[](IndexType i) const { return m_data[i]; };
  auto& operator[](IndexType i) { return m_data[i]; };

  const auto& getValues() const { return m_data; }

  std::vector<IndexType> indicesOf(IndexType v) const {
    std::vector<IndexType> result;
    for (IndexType ocid = 0; ocid < m_data.size(); ++ocid) {
      if (m_data[ocid] == v) {
        result.push_back(ocid);
      }
    }
    return result;
  }

  const auto size() const { return m_data.size(); }

 protected:
  std::vector<IndexType> m_data;
};

#endif

extern template class IndexTracker<int32_t>;
extern template class IndexTracker<int64_t>;
extern template class IndexTracker<uint32_t>;
extern template class IndexTracker<uint64_t>;

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_INDEX_TRACKER_HPP_
