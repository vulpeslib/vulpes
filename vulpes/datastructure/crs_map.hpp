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

// TODO: symmetric CrsMap

template <typename DataType, typename IndexType>
class CrsMap {
 public:
  template <bool Mutable>
  class RowView {
   public:
    using reference_t =
        typename std::conditional<Mutable, DataType &, const DataType &>::type;
    using pointer_t =
        typename std::conditional<Mutable, DataType *, const DataType *>::type;

    using iterator = pointer_t;
    using const_iterator = const pointer_t;

    iterator begin() { return m_data; }
    iterator end() { return m_data + m_size; }
    const_iterator begin() const { return m_data; }
    const_iterator end() const { return m_data + m_size; }

    RowView() : m_data(nullptr), m_size(0) {}

    RowView(pointer_t data, IndexType size) : m_data(data), m_size(size) {}

    const reference_t operator[](IndexType index) const {
      return m_data[index];
    }
    reference_t operator[](IndexType index) { return m_data[index]; }

    IndexType size() const { return m_size; }

   private:
    pointer_t const m_data;  // Pointer to the first element in the view
    const IndexType m_size;  // Number of elements in the view
  };

  using ConstRowView = RowView<false>;
  using MutableRowView = RowView<true>;

  explicit CrsMap(const std::vector<DataType> &data,
                  const std::vector<IndexType> &indices)
      : m_data(data), m_indices(indices) {}

  explicit CrsMap() = default;
  
  MutableRowView getRow(IndexType row_idx) {
    assert(row_idx < (IndexType)m_indices.size() - 1);
    assert(m_indices[row_idx] < (IndexType)m_data.size());
    assert(m_indices[row_idx + 1] <= (IndexType)m_data.size());
    return MutableRowView(&m_data[m_indices[row_idx]],
                          m_indices[row_idx + 1] - m_indices[row_idx]);
  }

  ConstRowView getRow(IndexType row_idx) const {
    assert(row_idx < (IndexType)m_indices.size() - 1);
    assert(m_indices[row_idx] < (IndexType)m_data.size());
    assert(m_indices[row_idx + 1] <= (IndexType)m_data.size());
    return ConstRowView(&m_data[m_indices[row_idx]],
                        m_indices[row_idx + 1] - m_indices[row_idx]);
  }

  IndexType size() const { return m_indices.size() - 1; }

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

 protected:
  std::vector<std::vector<DataType>> m_data;
};

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_CRS_MAP_HPP_