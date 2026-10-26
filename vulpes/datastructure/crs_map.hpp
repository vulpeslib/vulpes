// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_DATASTRUCTURE_CRS_MAP_HPP_
#define VULPES_DATASTRUCTURE_CRS_MAP_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <ostream>
#include <utility>
#include <variant>
#include <vector>

namespace vulpes {
namespace datastructure {

namespace internal {
/**
 * This template structure `StaticSelector` handles whether certain data should
 * be stored as a static constant or as a regular member, depending on the
 * template parameter.
 */
template <class T, bool Static, T Default = T{}>
struct StaticSelector {
  explicit StaticSelector(T value_) : value(value_) {}
  const T value;
};

template <class T, T Default>
struct StaticSelector<T, true, Default> {
  explicit StaticSelector(T /*unused*/) {}
  static constexpr T value = Default;
};
}  // namespace internal

/**
 * @class CrsMap
 * @tparam DataType The type of data to be stored in the CRS map.
 * @tparam IndexType The type used for indices in the CRS map.
 * @tparam RowSize Size of each row. If set to `-1`, the row size is dynamic.
 *
 * This class represents a Compressed Row Storage (CRS) structure, which works
 * like a vector of vectors for efficient storage. If `DataType` is a
 * `std::pair<IndexType, double>`, it models a CRS matrix. The row size can
 * either be fixed or dynamic based on the `RowSize` template argument.
 */
template <
    typename DataType,
    typename IndexType,
    IndexType RowSize = IndexType(-1)>
class CrsMap {
 public:
  /**
   * @class RowView
   * @tparam Mutable Boolean flag to indicate whether the row data is mutable.
   *
   * This class provides a view over a single row in the CRS map. The row's
   * elements can be accessed via iterators or array-style indexing.
   */
  template <bool Mutable>
  class RowView {
   public:
    /// Alias for the reference type, depending on mutability.
    using reference_t =
        typename std::conditional_t<Mutable, DataType&, const DataType&>;
    /// Alias for the pointer type, depending on mutability.
    using pointer_t =
        typename std::conditional_t<Mutable, DataType*, const DataType*>;

    /// Iterator type for mutable/non-mutable rows.
    using iterator = pointer_t;
    using const_iterator = const pointer_t;

    /**
     * @brief Get the beginning iterator of the row.
     * @return Iterator pointing to the first element.
     */
    iterator begin() { return m_data; }
    /**
     * @brief Get the ending iterator of the row.
     * @return Iterator pointing past the last element.
     */
    iterator end() { return m_data + size(); }
    /**
     * @brief Get the beginning iterator of the row (const version).
     * @return Const iterator pointing to the first element.
     */
    const_iterator begin() const { return m_data; }
    /**
     * @brief Get the ending iterator of the row (const version).
     * @return Const iterator pointing past the last element.
     */
    const_iterator end() const { return m_data + size(); }

    /**
     * @brief Constructor to create a view over a row.
     *
     * @param data Pointer to the row data.
     * @param size Size of the row (only used if RowSize is dynamic).
     */
    explicit RowView(pointer_t data, IndexType size)
        : m_data(data), m_size(size) {}

    /**
     * @brief Access an element in the row by index.
     *
     * @param index The index of the element to access.
     * @return Reference to the element (const version).
     */
    const reference_t operator[](IndexType index) const {
      return m_data[index];
    }

    /**
     * @brief Access an element in the row by index.
     *
     * @param index The index of the element to access.
     * @return Reference to the element (mutable version).
     */
    reference_t operator[](IndexType index) { return m_data[index]; }

    /**
     * @brief Get the size of the row.
     * @return Number of elements in the row.
     */
    constexpr IndexType size() const {
      if constexpr (RowSize == IndexType(-1)) {
        return m_size.value;
      } else {
        return RowSize;
      }
    }

    /**
     * @brief Get the data of the row.
     * @return Raw data of elements in the row.
     */
    constexpr pointer_t const data() const { return m_data; }

   private:
    /// Pointer to the first element in the row.
    pointer_t const m_data;
    /// Size of the row (either dynamic or static depending if RowSize == -1)
    internal::StaticSelector<IndexType, RowSize != IndexType(-1), RowSize>
        m_size;
  };

  using ConstRowView = RowView<false>;   ///< View for constant rows.
  using MutableRowView = RowView<true>;  ///< View for mutable rows.

  explicit CrsMap(const std::vector<std::vector<DataType>>& data) {
    m_indices.reserve(data.size() + 1);
    m_indices.push_back(0);
    for (size_t i = 0; i < data.size(); ++i) {
      m_indices.push_back(m_indices.back() + data[i].size());
      for (const auto& e : data[i]) {
        m_data.push_back(e);
      }
    }
  }

  /**
   * @brief Construct a `CrsMap` with the provided data and index arrays.
   *
   * @param data Vector containing the data.
   * @param indices Vector containing the indices.
   */
  explicit CrsMap(
      const std::vector<DataType>& data, const std::vector<IndexType>& indices)
      : m_data(data), m_indices(indices) {}

  template <class Archive>
  void serialize(Archive& ar, const unsigned int) {
    ar & m_data;
    ar & m_indices;
  }

  friend bool operator==(const CrsMap& lhs, const CrsMap& rhs) {
    return (lhs.m_data == rhs.m_data) && (lhs.m_indices == rhs.m_indices);
  }

  /**
   * @brief Constructor that initializes a CrsMap by moving the provided data
   * and indices.
   *
   * This constructor takes ownership of the provided data and indices vectors
   * by moving them into the internal storage. This allows efficient
   * initialization without copying the vectors, especially when compressing a
   * CrsMapUncompressed
   *
   * @param data A rvalue reference to a vector containing the data elements,
   * typically representing non-zero values in a compressed row storage (CRS)
   * format. The vector will be moved into the internal storage.
   * @param indices A rvalue reference to a vector containing the row indices in
   * the CRS format. The vector will be moved into the internal storage.
   *
   * @note After calling this constructor, the passed `data` and `indices`
   * vectors will be in a valid but unspecified state, as their contents will
   * have been moved into the CrsMap instance.
   */
  explicit CrsMap(
      std::vector<DataType>&& data, std::vector<IndexType>&& indices)
      : m_data(std::move(data)), m_indices(std::move(indices)) {}

  /// Default constructor.
  explicit CrsMap() = default;

  /**
   * @brief Get a mutable view over a row.
   *
   * @param row_idx Index of the row to access.
   * @return Mutable view of the row.
   */
  MutableRowView getRow(IndexType row_idx) {
    if constexpr (RowSize == IndexType(-1)) {
      assert(row_idx < (IndexType)m_indices.size() - 1);
      assert(
          (m_indices[row_idx] <= (IndexType)m_data.size()) ||
          (m_indices[row_idx] == 0 && m_data.size() == 0));
      assert(m_indices[row_idx + 1] <= (IndexType)m_data.size());
      return MutableRowView(
          m_data.data() + m_indices[row_idx],
          m_indices[row_idx + 1] - m_indices[row_idx]);
    } else {
      return MutableRowView(m_data.data() + row_idx * RowSize, RowSize);
    }
  }

  /**
   * @brief Get a constant view over a row.
   *
   * @param row_idx Index of the row to access.
   * @return Constant view of the row.
   */
  ConstRowView getRow(IndexType row_idx) const {
    if constexpr (RowSize == IndexType(-1)) {
      assert(row_idx < (IndexType)m_indices.size() - 1);
      assert(
          (m_indices[row_idx] <= (IndexType)m_data.size()) ||
          (m_indices[row_idx] == 0 && m_data.size() == 0));
      assert(m_indices[row_idx + 1] <= (IndexType)m_data.size());
      return ConstRowView(
          m_data.data() + m_indices[row_idx],
          m_indices[row_idx + 1] - m_indices[row_idx]);
    } else {
      return ConstRowView(m_data.data() + row_idx * RowSize, RowSize);
    }
  }

  /**
   * @brief Access a row using the subscript operator (constant version).
   *
   * @param row_idx Index of the row.
   * @return Constant view of the row.
   */
  ConstRowView operator[](IndexType row_idx) const { return getRow(row_idx); }
  /**
   * @brief Access a row using the subscript operator (mutable version).
   *
   * @param row_idx Index of the row.
   * @return Mutable view of the row.
   */
  MutableRowView operator[](IndexType row_idx) { return getRow(row_idx); }

  /**
   * @brief Access an element in the CRS map by row and column index (constant
   * version).
   *
   * This method allows access to an element in the compressed row storage (CRS)
   * matrix using both row and column indices. The access pattern differs based
   * on whether the row size is fixed or dynamic.
   *
   * @param row_idx The index of the row.
   * @param col_idx The index of the column within the specified row.
   * @return Constant reference to the element at the specified row and column.
   */
  const DataType& operator()(IndexType row_idx, IndexType col_idx) const {
    if constexpr (RowSize == IndexType(-1)) {
      return m_data[m_indices[row_idx] + col_idx];
    } else {
      return m_data[row_idx * RowSize + col_idx];
    }
  }

  /**
   * @brief Access an element in the CRS map by row and column index (mutable
   * version).
   *
   * This method allows mutable access to an element in the compressed row
   * storage (CRS) matrix using both row and column indices. The access pattern
   * differs based on whether the row size is fixed or dynamic.
   *
   * @param row_idx The index of the row.
   * @param col_idx The index of the column within the specified row.
   * @return Mutable reference to the element at the specified row and column.
   */
  DataType& operator()(IndexType row_idx, IndexType col_idx) {
    if constexpr (RowSize == IndexType(-1)) {
      return m_data[m_indices[row_idx] + col_idx];
    } else {
      return m_data[row_idx * RowSize + col_idx];
    }
  }

  /**
   * @brief Get the number of rows in the CRS map.
   *
   * @return The number of rows.
   */
  IndexType size() const {
    if constexpr (RowSize == IndexType(-1)) {
      return m_indices.size() - 1;
    } else {
      return m_data.size() / RowSize;
    }
  }

  /**
   * @brief Get a CrsMap with the rows of the passed indexes.
   *
   * @param subindices The indexes of the rows to keep.
   *
   * @return A CrsMap.
   */
  auto slice(const std::vector<IndexType>& subindices) const {
    std::decay_t<decltype(*this)> slice_map({}, {});
    if constexpr (RowSize == IndexType(-1)) {
      slice_map.m_indices.push_back(0);
      for (std::size_t i = 0; i < subindices.size(); ++i) {
        const auto idx = subindices[i];
        assert(idx + 1 < static_cast<IndexType>(m_indices.size()));
        const IndexType row_size = m_indices[idx + 1] - m_indices[idx];
        slice_map.m_indices.push_back(row_size + slice_map.m_indices.back());
        for (IndexType j = 0; j < row_size; ++j) {
          slice_map.m_data.push_back(m_data[m_indices[idx] + j]);
        }
      }
    } else {
      slice_map.m_data.resize(RowSize * subindices.size());
      for (std::size_t i = 0; i < subindices.size(); ++i) {
        const auto idx = subindices[i];
        for (IndexType j = 0; j < RowSize; ++j) {
          slice_map.m_data[i * RowSize + j] = m_data[idx * RowSize + j];
        }
      }
    }
    return slice_map;
  }

  /**
   * @brief Get a CrsMap obtained by applying a permutation to this instance.
   *
   * @param perm The new permutation of the elements.
   * @param perm_inv The inverse of perm
   *
   * @return A CrsMap.
   */
  auto permute(
      const std::vector<IndexType>& perm,
      const std::vector<IndexType>& perm_inv) const {
    assert(perm.size() == perm_inv.size());
    assert(perm.size() == static_cast<std::size_t>(size()));
    std::decay_t<decltype(*this)> slice_map({}, {});
    if constexpr (RowSize == IndexType(-1)) {
      slice_map.m_indices.push_back(0);
      for (std::size_t i = 0; i < perm_inv.size(); ++i) {
        const auto idx = perm_inv[i];
        assert(static_cast<std::size_t>(idx + 1) < m_indices.size());
        const IndexType row_size = m_indices[idx + 1] - m_indices[idx];
        slice_map.m_indices.push_back(row_size + slice_map.m_indices.back());
        for (IndexType j = 0; j < row_size; ++j) {
          slice_map.m_data.push_back(perm[m_data[m_indices[idx] + j]]);
        }
      }
    } else {
      static_assert(RowSize * 0 && "NotImplemented");
    }
    return slice_map;
  }

  /**
   * @brief Remove in-place all entries with a certain value
   *
   * @param value_to_remove The value to remove.
   *
   */
  void remove(const DataType& value_to_remove) {
    if (m_indices.size() < 1) {
      return;
    }
    size_t curr = 0;
    size_t row_start = 0;
    for (size_t row = 0; row < m_indices.size() - 1; ++row) {
      size_t row_end = m_indices[row + 1];
      for (size_t i = row_start; i < row_end; ++i) {
        if (m_data[i] != value_to_remove) {
          m_data[curr++] = m_data[i];
        }
      }
      m_indices[row + 1] = curr;
      row_start = row_end;
    }
    m_data.resize(curr);
  }

  void pushBack(const std::vector<DataType>& row) {
    m_data.reserve(m_data.size() + row.size());
    for (const auto& e : row) {
      m_data.push_back(e);
    }
    m_indices.push_back(m_data.size());
  }

  /**
   * @brief Constant accessor to the data buffer.
   */
  const auto& data() const { return m_data; }
  /**
   * @brief Constant accessor to the indices buffer.
   */
  const auto& indices() const { return m_indices; }
  /**
   * @brief Accessor to the data buffer.
   */
  auto& data() { return m_data; }
  /**
   * @brief Accessor to the indices buffer.
   */
  auto& indices() { return m_indices; }

 protected:
  /// Vector storing the data.
  std::vector<DataType> m_data;
  /// Vector storing the indices.
  std::vector<IndexType> m_indices;
};

/**
 * @brief Overloaded stream insertion operator for `CrsMap` objects.
 *
 * This function outputs the contents of a `CrsMap` to an output stream in a
 * readable format.
 *
 * @tparam DataType The type of data stored in the `CrsMap`.
 * @tparam IndexType The type used for indexing rows and columns in the
 * `CrsMap`.
 * @tparam RowSize The fixed size of each row in the `CrsMap`.
 * @param os The output stream to which the `CrsMap` will be written.
 * @param map The `CrsMap` object to output.
 * @return A reference to the output stream after writing the `CrsMap`.
 *
 * @details
 * The function writes the `CrsMap` row by row, displaying each row's index and
 * contents. The format is:
 * ```
 * CrsMap with <number_of_rows> rows:
 * Row <row_index>: [ <element_1> <element_2> ... ]
 * ```
 * Each element in a row is separated by a space, and rows are displayed on
 * separate lines.
 */
template <typename DataType, typename IndexType, IndexType RowSize>
std::ostream& operator<<(
    std::ostream& os, const CrsMap<DataType, IndexType, RowSize>& map) {
  os << "CrsMap with " << map.size() << " rows:\n";
  for (IndexType row_idx = 0; row_idx < map.size(); ++row_idx) {
    os << "Row " << row_idx << ": ";
    os << "[ ";
    for (const auto& elem : map[row_idx]) {
      os << elem << " ";
    }
    os << "]\n";
  }
  return os;
}

/**
 * @class SmallVector
 * @tparam T The type of the elements to be stored.
 * @tparam N The maximum size before switching to dynamic storage.
 *
 * This class behaves like a vector but uses coalesced memory for small sizes
 * (up to `N` elements). Beyond that, it switches to dynamic memory.
 *
 * @note: iteration on the elements via iterators might be more performant
 * than access with operator[] since the latter has a size check at each call
 */
template <typename T, std::size_t N>
class SmallVector {
 public:
  using iterator = T*;              ///< Iterator for mutable access.
  using const_iterator = const T*;  ///< Iterator for constant access.

  /**
   * @brief Returns an iterator pointing to the beginning of the storage.
   *
   * This function provides an iterator to the first element of the underlying
   * storage, whether it's statically or dynamically allocated. The type of
   * storage (either `StaticStorage` or `DynamicStorage`) is determined at
   * runtime using `std::variant`.
   *
   * @return iterator A pointer to the first element of the storage.
   */
  iterator begin() {
    if (std::holds_alternative<StaticStorage>(m_storage)) {
      return std::get<StaticStorage>(m_storage).data();
    }
    return std::get<DynamicStorage>(m_storage).data();
  }

  /**
   * @brief Returns an iterator pointing to the end of the storage.
   *
   * This function provides an iterator to one past the last element of the
   * underlying storage. It ensures that the iterator points to the correct end,
   * whether using `StaticStorage` or `DynamicStorage`.
   *
   * @return iterator A pointer to one past the last element of the storage.
   */
  iterator end() {
    if (std::holds_alternative<StaticStorage>(m_storage)) {
      return std::get<StaticStorage>(m_storage).data() + m_size;
    }
    return std::get<DynamicStorage>(m_storage).data() + m_size;
  }

  /**
   * @brief Returns a const iterator pointing to the beginning of the storage.
   *
   * This const-qualified version provides a constant iterator to the first
   * element of the storage, ensuring that the data cannot be modified. It
   * supports both `StaticStorage` and `DynamicStorage`.
   *
   * @return const_iterator A constant pointer to the first element of the
   * storage.
   */
  const_iterator begin() const {
    if (std::holds_alternative<StaticStorage>(m_storage)) {
      return std::get<StaticStorage>(m_storage).data();
    }
    return std::get<DynamicStorage>(m_storage).data();
  }

  /**
   * @brief Returns a const iterator pointing to the end of the storage.
   *
   * This const-qualified version provides a constant iterator to the last
   * element of the storage, ensuring that the data cannot be modified. It
   * supports both `StaticStorage` and `DynamicStorage`.
   *
   * @return const_iterator A constant pointer to the last element of the
   * storage.
   */
  const_iterator end() const {
    if (std::holds_alternative<StaticStorage>(m_storage)) {
      return std::get<StaticStorage>(m_storage).data() + m_size;
    }
    return std::get<DynamicStorage>(m_storage).data() + m_size;
  }

  /// Default constructor.
  SmallVector() : m_size(0) {}

  /**
   * @brief Constructor to initialize the vector with an initializer list.
   *
   * @param init_list List of elements to initialize the vector.
   */
  SmallVector(std::initializer_list<T> init_list) : m_size(init_list.size()) {
    if (m_size <= N) {
      std::copy(
          init_list.begin(), init_list.end(),
          std::get<StaticStorage>(m_storage).begin());
    } else {
      m_storage = DynamicStorage(init_list);
    }
  }

  SmallVector(const T* begin, const T* end) {
    if (end < begin) {
      m_size = begin - end;
      if (m_size <= N) {
        std::copy(
            std::make_reverse_iterator(begin), std::make_reverse_iterator(end),
            std::get<StaticStorage>(m_storage).begin());
      } else {
        m_storage = DynamicStorage(
            std::make_reverse_iterator(begin), std::make_reverse_iterator(end));
      }
    } else {
      m_size = end - begin;
      if (m_size <= N) {
        std::copy(begin, end, std::get<StaticStorage>(m_storage).begin());
      } else {
        m_storage = DynamicStorage(begin, end);
      }
    }
  }

  /**
   * @brief Add an element to the end of the vector.
   *
   * @param value The value to be added.
   */
  void push_back(const T& value) {
    if (m_size < N) {
      std::get<StaticStorage>(m_storage)[m_size] = value;
    } else {
      // Switch to dynamic storage if we haven't yet
      if (std::holds_alternative<StaticStorage>(m_storage)) {
        // Move elements from static storage to dynamic vector
        std::vector<T> dynamic_storage;
        dynamic_storage.reserve(m_size + 1);
        for (std::size_t i = 0; i < m_size; ++i) {
          dynamic_storage.push_back(std::get<StaticStorage>(m_storage)[i]);
        }
        m_storage = std::move(dynamic_storage);
      }
      std::get<DynamicStorage>(m_storage).push_back(value);
    }
    ++m_size;
  }

  /**
   * @brief Constructs an element in-place at the end of the vector.
   *
   * This method constructs an element directly in the storage without the need
   * for creating a temporary object, providing better performance in some
   * cases.
   *
   * @tparam Args Types of the arguments to forward to the constructor of `T`.
   * @param args Arguments to forward to the constructor of `T`.
   */
  template <typename... Args>
  void emplace_back(Args&&... args) {
    if (m_size < N) {
      std::get<StaticStorage>(m_storage)[m_size] = T{args...};
    } else {
      // Switch to dynamic storage if we haven't yet
      if (std::holds_alternative<StaticStorage>(m_storage)) {
        // Move elements from static storage to dynamic vector
        std::vector<T> dynamic_storage;
        dynamic_storage.reserve(m_size + 1);
        for (std::size_t i = 0; i < m_size; ++i) {
          dynamic_storage.push_back(std::get<StaticStorage>(m_storage)[i]);
        }
        m_storage = std::move(dynamic_storage);
      }
      std::get<DynamicStorage>(m_storage).emplace_back(
          std::forward<Args>(args)...);
    }
    ++m_size;
  }

  /**
   * @brief Assign the values in range [first, last) to the container.
   *
   * @tparam InputIt The iterator type.
   * @param first The begin of the assign range.
   * @param last The end of the assign range.
   */
  template <class InputIt>
  void assign(InputIt first, InputIt last) {
    m_size = std::distance(first, last);
    if (m_size <= N) {
      m_storage.template emplace<StaticStorage>();
      std::copy(first, last, std::get<StaticStorage>(m_storage).begin());
    } else {
      m_storage.template emplace<DynamicStorage>(first, last);
    }
  }

  /**
   * @brief Access an element by index (mutable).
   *
   * @param index The index of the element to access.
   * @return Reference to the element.
   */
  T& operator[](std::size_t index) {
    assert(index < m_size);
    if (std::holds_alternative<StaticStorage>(m_storage)) {
      return std::get<StaticStorage>(m_storage)[index];
    }
    return std::get<DynamicStorage>(m_storage)[index];
  }

  /**
   * @brief Access an element by index (constant).
   *
   * @param index The index of the element to access.
   * @return Constant reference to the element.
   */
  const T& operator[](std::size_t index) const {
    assert(index < m_size);
    if (std::holds_alternative<StaticStorage>(m_storage)) {
      return std::get<StaticStorage>(m_storage)[index];
    }
    return std::get<DynamicStorage>(m_storage)[index];
  }

  /**
   * @brief Get the number of elements in the vector.
   *
   * @return The size of the vector.
   */
  constexpr std::size_t size() const { return m_size; }

 private:
  using StaticStorage = std::array<T, N>;  ///< Static array for small sizes
  using DynamicStorage = std::vector<T>;  ///< Dynamic storage for larger sizes.

  /// Variant storing either static or dynamic memory.
  std::variant<StaticStorage, DynamicStorage> m_storage;
  std::size_t m_size;  ///< Number of elements in the vector.
};

/**
 * @brief A class that behaves like a vector of vectors, providing automatic row
 * range checking.
 *
 * This class is designed to store (staggered) 2D data efficiently using a
 * vector of `SmallVector` objects. It provides automatic range checking of the
 * rows, ensuring valid access to the elements. A key performance improvement
 * over a standard vector of vectors is the usage of coalescent memory for rows,
 * up to a threshold specified by template parameter `N`. Each row is
 * implemented as a `SmallVector`, which can dynamically switch between static
 * and dynamic storage based on the size of the row.
 *
 * @tparam DataType The type of data to be stored in the 2D structure.
 * @tparam N The size threshold after which rows are stored dynamically.
 * Defaults to 16.
 *
 * @note: if the number of columns is fixed, it is better to use
 * another datastucture.
 */
template <typename DataType, std::size_t N = 16>
class CrsMapUncompressed {
 public:
  CrsMapUncompressed() = default;

  /**
   * @brief Constructs a `CrsMapUncompressed` object with an initializer list of
   * `SmallVector` objects.
   * @param init_list An initializer list containing `SmallVector` objects to
   * initialize the map.
   */
  CrsMapUncompressed(std::initializer_list<SmallVector<DataType, N>> init_list)
      : m_data(init_list) {}

  /**
   * @brief Returns an iterator to the beginning of the map.
   * @return An iterator to the first `SmallVector` in the map.
   */
  constexpr auto begin() { return m_data.begin(); }
  /**
   * @brief Returns an iterator to the end of the map.
   * @return An iterator to one past the last `SmallVector` in the map.
   */
  constexpr auto end() { return m_data.end(); }
  /**
   * @brief Returns a constant iterator to the beginning of the map.
   * @return A constant iterator to the first `SmallVector` in the map.
   */
  constexpr auto begin() const { return m_data.begin(); }
  /**
   * @brief Returns a constant iterator to the end of the map.
   * @return A constant iterator to one past the last `SmallVector` in the map.
   */
  constexpr auto end() const { return m_data.end(); }
  /**
   * @brief Returns a constant reference to the last row of the map.
   * @return A constant reference to the last row.
   */
  constexpr const auto& back() const { return m_data.back(); }
  /**
   * @brief Returns a reference to the last row of the map.
   * @return A reference to the last row.
   */
  constexpr auto& back() { return m_data.back(); }

  /**
   * @brief Resizes the map to contain the specified number of `SmallVector`
   * objects.
   * @param new_size The new size of the map.
   */
  constexpr void resize(std::size_t new_size) { m_data.resize(new_size); }

  /**
   * @brief Accesses a `SmallVector` at the given index.
   * @param idx The index of the `SmallVector` to access.
   * @return A reference to the `SmallVector` at the specified index.
   * @note This method is constant.
   */
  constexpr const SmallVector<DataType, N>& operator[](std::size_t idx) const {
    return m_data[idx];
  }
  /**
   * @brief Accesses a `SmallVector` at the given index.
   * @param idx The index of the `SmallVector` to access.
   * @return A reference to the `SmallVector` at the specified index.
   */
  constexpr SmallVector<DataType, N>& operator[](std::size_t idx) {
    return m_data[idx];
  }
  /**
   * @brief Appends a copy of a `SmallVector` to the map.
   * @param value The `SmallVector` to append.
   */
  constexpr void push_back(const SmallVector<DataType, N>& value) {
    m_data.push_back(value);
  }
  /**
   * @brief Appends an rvalue `SmallVector` to the map.
   * @param value An rvalue reference to the `SmallVector` to append.
   */
  constexpr void push_back(SmallVector<DataType, N>&& value) {
    m_data.push_back(std::move(value));
  }

  template <class... Args>
  constexpr void emplace_back(Args&&... args) {
    m_data.emplace_back(std::forward<Args>(args)...);
  }

  /**
   * @brief Access a row of the matrix as a mutable reference.
   *
   * Retrieves a mutable reference to the row at the given index. If the index
   * exceeds the current size of the row data, the matrix will resize to
   * accommodate the new index.
   *
   * @param row_idx The index of the row to access.
   * @return SmallVector<DataType, N>& A mutable reference to the `SmallVector`
   * representing the row at the specified index.
   */
  SmallVector<DataType, N>& getRow(std::size_t row_idx) {
    if (row_idx >= static_cast<std::size_t>(m_data.size())) {
      m_data.resize(row_idx + 1);
    }
    return m_data[row_idx];
  }

  /**
   * @brief Compresses the uncompressed CrsMap into a compressed format.
   *
   * Converts the uncompressed representation of the matrix (stored as a vector
   * of `SmallVector` rows) into a compressed row storage (CRS) format. The
   * resulting `CrsMap` contains the data and indices vectors, which represent
   * the compressed matrix structure.
   *
   * @return CrsMap<DataType> A compressed representation of the
   * matrix in CRS format.
   */
  template <typename IndexType>
  CrsMap<DataType, IndexType> compress() const {
    std::vector<DataType> data;
    std::vector<IndexType> indices = {0};
    for (size_t i = 0; i < m_data.size(); ++i) {
      indices.push_back(indices.back() + m_data[i].size());
      for (const auto& e : m_data[i]) {
        data.push_back(e);
      }
    }
    return CrsMap(std::move(data), std::move(indices));
  }

  /**
   * @brief Returns the number of rows in the matrix.
   *
   * @return std::size_t The number of rows currently stored in the matrix.
   */
  std::size_t size() const { return m_data.size(); }

 protected:
  /**
   * @brief The internal data structure representing the rows of the matrix.
   *
   * Each row is stored as a `SmallVector`, which optimizes memory usage by
   * switching between static and dynamic storage as necessary, based on the
   * number of elements in each row.
   */
  std::vector<SmallVector<DataType, N>> m_data;
};

template <typename DataType>
using CrsMapUncompressedVariant = std::variant<
    CrsMapUncompressed<DataType, 4>,
    CrsMapUncompressed<DataType, 8>,
    CrsMapUncompressed<DataType, 16>,
    CrsMapUncompressed<DataType, 32>,
    CrsMapUncompressed<DataType, 64>,
    CrsMapUncompressed<DataType, 128>,
    CrsMapUncompressed<DataType, 256>,
    CrsMapUncompressed<DataType, 512>,
    CrsMapUncompressed<DataType, 1024>,
    CrsMapUncompressed<DataType, 2048>,
    CrsMapUncompressed<DataType, 4096>,
    CrsMapUncompressed<DataType, 8192>>;

/**
 * @brief Function that builds an UncompressedCrsMap with at least a certain
 * static storage, up to 8192 elements
 *
 * It may happen that you do not know at compile time a good static size to save
 * the uncompressed data of your map. This function builds a variant with at
 * least a certain amount of static storage up to 8192 elements.
 *
 * @warning the overhead of dispatching an std::visit to the std::variant might
 * be significant
 *
 * @return std::variant containing an UncompressedCrsMap
 */
template <typename DataType>
CrsMapUncompressedVariant<DataType>
getUncompressedCrsMapWithStaticStorageGreaterThan(std::size_t static_size) {
  if (static_size <= 4) {
    return CrsMapUncompressed<DataType, 4>();
  } else if (static_size <= 8) {
    return CrsMapUncompressed<DataType, 8>();
  } else if (static_size <= 16) {
    return CrsMapUncompressed<DataType, 16>();
  } else if (static_size <= 32) {
    return CrsMapUncompressed<DataType, 32>();
  } else if (static_size <= 64) {
    return CrsMapUncompressed<DataType, 64>();
  } else if (static_size <= 128) {
    return CrsMapUncompressed<DataType, 128>();
  } else if (static_size <= 256) {
    return CrsMapUncompressed<DataType, 256>();
  } else if (static_size <= 512) {
    return CrsMapUncompressed<DataType, 512>();
  } else if (static_size <= 1024) {
    return CrsMapUncompressed<DataType, 1024>();
  } else if (static_size <= 2048) {
    return CrsMapUncompressed<DataType, 2048>();
  } else if (static_size <= 4096) {
    return CrsMapUncompressed<DataType, 4096>();
  } else if (static_size <= 8192) {
    return CrsMapUncompressed<DataType, 8192>();
  } else {
    return CrsMapUncompressed<DataType, 4>();
  }
}

/**
 * @brief Overloaded stream insertion operator for `CrsMapUncompressed` objects.
 *
 * This function outputs the contents of a `CrsMapUncompressed` to an output
 * stream in a readable format.
 *
 * @tparam DataType The type of data stored in the `CrsMapUncompressed`.
 * @tparam N The fixed size of each `SmallVector` in the `CrsMapUncompressed`.
 * @param os The output stream to which the `CrsMapUncompressed` will be
 * written.
 * @param map The `CrsMapUncompressed` object to output.
 * @return A reference to the output stream after writing the
 * `CrsMapUncompressed`.
 *
 * @details
 * The function writes the `CrsMapUncompressed` row by row, displaying each
 * row's index and contents. The format is:
 * ```
 * CrsMapUncompressed with <number_of_rows> rows:
 * Row <row_index>: [ <element_1> <element_2> ... ]
 * ```
 * Each element in a row is separated by a space, and rows are displayed on
 * separate lines.
 */
template <typename DataType, std::size_t N>
std::ostream& operator<<(
    std::ostream& os, const CrsMapUncompressed<DataType, N>& map) {
  os << "CrsMapUncompressed with " << map.size() << " rows:\n";
  for (std::size_t row_idx = 0; row_idx < map.size(); ++row_idx) {
    os << "Row " << row_idx << ": ";
    os << "[ ";
    for (const auto& elem : map[row_idx]) {
      os << elem << " ";
    }
    os << "]\n";
  }
  return os;
}

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_CRS_MAP_HPP_
