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

#ifndef VULPES_DATASTRUCTURE_INDEX_TRACKER_HPP_
#define VULPES_DATASTRUCTURE_INDEX_TRACKER_HPP_

#include <cassert>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace vulpes {
namespace datastructure {

/**
 * @class IndexTracker
 * @brief A high-performance index tracker with efficient lookup and update of
 * indices by value.
 *
 * Owns a copy of a vector of integers and maintains reverse-indexed linked
 * lists to allow fast updates and queries of all positions of a given value.
 */
class IndexTracker {
 public:
  /**
   * @brief Sentinel value used to indicate 'not found'.
   */
  static constexpr std::size_t npos = static_cast<std::size_t>(-1);

  /**
   * @class Reference
   * @brief Proxy reference type for element access with automatic index
   * tracking update.
   */
  class Reference {
   public:
    Reference(IndexTracker& tracker, std::size_t idx);

    /** @brief Implicit conversion to std::size_t for reading value. */
    operator std::size_t() const;

    /** @brief Assignment from new value triggers internal update logic. */
    Reference& operator=(std::size_t new_v);

    /** @brief Assignment from another Reference. */
    Reference& operator=(const Reference& other);

   private:
    IndexTracker& m_tracker;
    std::size_t m_idx;
  };

  /**
   * @brief Constructor from any integral vector. Values are cast to
   * std::size_t.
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
      m_data.push_back(static_cast<std::size_t>(v));
    }

    m_head.assign(m_V, npos);
    m_next.assign(m_N, npos);
    m_prev.assign(m_N, npos);

    for (std::size_t i = 0; i < m_N; ++i) {
      std::size_t v = m_data[i];
      assert(v < m_V);
      m_next[i] = m_head[v];
      m_prev[i] = npos;
      if (m_head[v] != npos) {
        m_prev[m_head[v]] = i;
      }
      m_head[v] = i;
    }
  }

  ~IndexTracker() = default;

  /** @brief Returns a proxy reference to an element at index i. */
  Reference operator[](std::size_t i);

  /** @brief Const access to element at index i. */
  std::size_t operator[](std::size_t i) const;

  /**
   * @brief Returns a vector of all indices whose value equals v.
   * @param v the value to search for
   * @return vector of indices
   */
  std::vector<std::size_t> indicesOf(std::size_t v) const;

  /**
   * @brief Applies a callback to each index that maps to the given value.
   * @tparam F Callable object
   * @param v value to iterate over
   * @param f callback accepting index
   */
  template <typename F>
  void forEachIndex(std::size_t v, F f) const {
    if (v >= m_V) {
      return;
    }
    for (std::size_t i = m_head[v]; i != npos; i = m_next[i]) {
      f(i);
    }
  }

  /** @brief Returns the number of tracked elements. */
  std::size_t size() const { return m_N; }

 private:
  friend class Reference;

  void updateIndex(std::size_t i, std::size_t new_v);

  std::vector<std::size_t> m_data;
  std::size_t m_N{};
  std::size_t m_V{};
  std::vector<std::size_t> m_head;
  std::vector<std::size_t> m_next;
  std::vector<std::size_t> m_prev;
};

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_INDEX_TRACKER_HPP_
