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

#ifndef VULPES_DATASTRUCTURE_CRS_MAP_HPP_
#define VULPES_DATASTRUCTURE_CRS_MAP_HPP_

#include <vector>

namespace vulpes {
namespace datastructure {

namespace {
template <class T, bool Static, T Default = T{}>
struct StaticSelector {
  explicit StaticSelector(T value_) : value(value_) {}
  const T value;
};

template <class T, T Default>
struct StaticSelector<T, true, Default> {
  explicit StaticSelector(T) {}
  static constexpr T value = Default;
};
}  // namespace

template <typename DataType, typename IndexType,
          IndexType RowSize = IndexType(-1)>
class CrsMap {
 public:
  template <bool Mutable>
  class RowView {
   public:
    using reference_t =
        typename std::conditional_t<Mutable, DataType &, const DataType &>;
    using pointer_t =
        typename std::conditional_t<Mutable, DataType *, const DataType *>;

    using iterator = pointer_t;
    using const_iterator = const pointer_t;

    iterator begin() { return m_data; }
    iterator end() { return m_data + size(); }
    const_iterator begin() const { return m_data; }
    const_iterator end() const { return m_data + size(); }

    explicit RowView(pointer_t data, IndexType size)
        : m_data(data), m_size(size) {}

    const reference_t operator[](IndexType index) const {
      return m_data[index];
    }
    reference_t operator[](IndexType index) { return m_data[index]; }

    constexpr IndexType size() const {
      if constexpr (RowSize == IndexType(-1))
        return m_size.value;
      else
        return RowSize;
    }

   private:
    // Pointer to the first element in the view
    pointer_t const m_data;
    // Number of elements in the view
    StaticSelector<IndexType, RowSize != IndexType(-1), RowSize> m_size;
  };

  using ConstRowView = RowView<false>;
  using MutableRowView = RowView<true>;

  explicit CrsMap(const std::vector<DataType> &data,
                  const std::vector<IndexType> &indices)
      : m_data(data), m_indices(indices) {}

  explicit CrsMap() = default;

  MutableRowView getRow(IndexType row_idx) {
    if constexpr (RowSize == IndexType(-1)) {
      assert(row_idx < (IndexType)m_indices.size() - 1);
      assert(m_indices[row_idx] < (IndexType)m_data.size());
      assert(m_indices[row_idx + 1] <= (IndexType)m_data.size());
      return MutableRowView(&m_data[m_indices[row_idx]],
                            m_indices[row_idx + 1] - m_indices[row_idx]);
    } else {
      return MutableRowView(&m_data[row_idx * RowSize], RowSize);
    }
  }

  ConstRowView getRow(IndexType row_idx) const {
    if constexpr (RowSize == IndexType(-1)) {
      assert(row_idx < (IndexType)m_indices.size() - 1);
      assert(m_indices[row_idx] < (IndexType)m_data.size());
      assert(m_indices[row_idx + 1] <= (IndexType)m_data.size());
      return ConstRowView(&m_data[m_indices[row_idx]],
                          m_indices[row_idx + 1] - m_indices[row_idx]);
    } else {
      return ConstRowView(&m_data[row_idx * RowSize], RowSize);
    }
  }

  ConstRowView operator[](IndexType row_idx) const { return getRow(row_idx); }
  MutableRowView operator[](IndexType row_idx) { return getRow(row_idx); }

  IndexType size() const {
    if constexpr (RowSize == IndexType(-1)) {
      return m_indices.size() - 1;
    } else {
      return m_data.size() / RowSize;
    }
  }

 protected:
  std::vector<DataType> m_data;
  std::vector<IndexType> m_indices;
};

template <typename DataType, typename IndexType>
class CrsMapUncompressed {
 public:
  const std::vector<DataType> &getRow(IndexType row_idx) const {
    if (row_idx >= static_cast<IndexType>(m_data.size()))
      m_data.resize(row_idx + 1);
    return m_data[row_idx];
  }

  std::vector<DataType> &getRow(IndexType row_idx) {
    if (row_idx >= static_cast<IndexType>(m_data.size()))
      m_data.resize(row_idx + 1);
    return m_data[row_idx];
  }

  CrsMap<DataType, IndexType> compress() const {
    std::vector<DataType> data;
    std::vector<IndexType> indices = {0};
    for (size_t i = 0; i < m_data.size(); ++i) {
      indices.push_back(indices.back() + m_data[i].size());
      for (const auto &e : m_data[i]) data.push_back(e);
    }
    return CrsMap(data, indices);
  }

  IndexType size() const { return m_data.size(); }
  const auto &data() const { return m_data; }
  auto &data() { return m_data; }

 protected:
  std::vector<std::vector<DataType>> m_data;
};

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_CRS_MAP_HPP_