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

#ifndef VULPES_DATASTRUCTURE_TENSOR_HPP_
#define VULPES_DATASTRUCTURE_TENSOR_HPP_

#include <type_traits>
#include <vector>

namespace vulpes {
namespace datastructure {

/**
 * @brief A class that represents a triangular or square matrix,
 *        with optional support for tensor-like multi-dimensional data.
 *
 * The `TriMatrix` class is a templated matrix data structure that can store
 * elements in either triangular or full (square) format. Namely it offers a
 * coalescent representation for data when you know that the indexes of the
 * tensor i, j satisfy i + j < tri_dim. It also supports third-order tensor data
 * if enabled through template parameters.
 *
 * @tparam Triangular Specifies whether the matrix is triangular. If true,
 *                    only the upper triangular part is stored.
 * @tparam Tensor Specifies whether the matrix operates as a tensor with
 * additional dimensions.
 * @tparam DataType The data type of elements stored in the matrix (e.g.,
 * `double`, `float`).
 * @tparam IndexType The data type for indexing the matrix (typically `int` or
 * `size_t`).
 * @tparam StorageType The container where to save the data. By default an
 * std::vector, other used options are a const pointer, indicating that this is
 * an not-owning view of some data
 */
template <
    bool Triangular,
    bool Tensor,
    typename DataType,
    typename IndexType,
    typename StorageType = std::vector<DataType>>
class TriMatrix {
 public:
  /**
   * @brief Constructor for a non-tensor matrix.
   *
   * This constructor initializes a triangular or square matrix,
   * depending on the value of `Triangular`.
   *
   * @tparam T Template parameter for SFINAE control.
   * @param tri_dim The dimension of the matrix (i.e., the number of
   * rows/columns). If `Triangular` is true, only the upper triangular part is
   * stored.
   *
   * @note This constructor can only be used when `Tensor` is false.
   */
  template <
      typename T = void,
      typename = std::enable_if_t<
          !Tensor && std::is_same_v<StorageType, std::vector<DataType>>,
          T>>
  explicit TriMatrix(IndexType tri_dim)
      : m_tri_dim(tri_dim),
        m_tensor_size(1ULL),
        m_tri_size(
            Triangular ? (tri_dim + 1) * tri_dim / 2 : tri_dim * tri_dim),
        m_numel(m_tri_size * m_tensor_size),
        m_data(m_tri_size * m_tensor_size, DataType(0)) {}

  /**
   * @brief Copy-constructor (almost).
   *
   * This constructor initializes the tensor from the underlying data buffer.
   * Especially usefull for constructing data views (pass the pointer to the
   * data)
   *
   */
  explicit TriMatrix(const StorageType& data, IndexType tri_dim)
      : m_tri_dim(tri_dim),
        m_tensor_size(1ULL),
        m_tri_size(
            Triangular ? (tri_dim + 1) * tri_dim / 2 : tri_dim * tri_dim),
        m_numel(m_tri_size * m_tensor_size),
        m_data(data) {}

  /**
   * @brief Constructor for a tensor-like matrix.
   *
   * This constructor initializes a matrix with tensor support, adding an extra
   * dimension for multi-dimensional data.
   *
   * @tparam T Template parameter for SFINAE control.
   * @param tri_dim The dimension of the matrix.
   * @param tensor_size The size of the additional tensor dimension.
   *
   * @note This constructor can only be used when `Tensor` is true.
   */
  template <
      typename T = void,
      typename = std::enable_if_t<
          Tensor && std::is_same_v<StorageType, std::vector<DataType>>,
          T>>
  explicit TriMatrix(IndexType tri_dim, IndexType tensor_size)
      : m_tri_dim(tri_dim),
        m_tensor_size(tensor_size),
        m_tri_size(
            Triangular ? (tri_dim + 1) * tri_dim / 2 : tri_dim * tri_dim),
        m_numel(m_tri_size * m_tensor_size),
        m_data(m_tri_size * tensor_size, DataType(0)) {}

  /**
   * @brief Accessor for non-tensor matrices (const version).
   *
   * This function returns the matrix element at position `(i, j)`.
   * If `Triangular` is true, the indices must be within the upper triangular
   * part.
   *
   * @tparam T Template parameter for SFINAE control.
   * @param i Row index.
   * @param j Column index.
   * @return The element at position `(i, j)`.
   *
   * @note This function can only be used when `Tensor` is false.
   */
  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j) const {
    return m_data[ij(i, j)];
  }

  /**
   * @brief Accessor for tensor matrices (const version).
   *
   * This function returns the matrix element at position `(i, j, k)`, where `k`
   * corresponds to the extra tensor dimension.
   *
   * @tparam T Template parameter for SFINAE control.
   * @param i Row index.
   * @param j Column index.
   * @param k Tensor dimension index.
   * @return The element at position `(i, j, k)`.
   *
   * @note This function can only be used when `Tensor` is true.
   */
  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j, IndexType k) const {
    return m_data[ijk(i, j, k)];
  }

  /**
   * @brief Mutator for non-tensor matrices.
   *
   * This function allows modification of the matrix element at position `(i,
   * j)`.
   *
   * @tparam T Template parameter for SFINAE control.
   * @param i Row index.
   * @param j Column index.
   * @return A reference to the element at position `(i, j)`.
   *
   * @note This function can only be used when `Tensor` is false.
   */
  template <
      typename T = void,
      typename = std::enable_if_t<
          !Tensor && std::is_same_v<StorageType, std::vector<DataType>>,
          T>>
  DataType& operator()(IndexType i, IndexType j) {
    return m_data[ij(i, j)];
  }

  /**
   * @brief Mutator for tensor matrices.
   *
   * This function allows modification of the matrix element at position `(i, j,
   * k)`.
   *
   * @tparam T Template parameter for SFINAE control.
   * @param i Row index.
   * @param j Column index.
   * @param k Tensor dimension index.
   * @return A reference to the element at position `(i, j, k)`.
   *
   * @note This function can only be used when `Tensor` is true.
   */
  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  DataType& operator()(IndexType i, IndexType j, IndexType k) {
    return m_data[ijk(i, j, k)];
  }

  /**
   * @brief Dimension n of the \f$n \times n\f$ matrix (or one slice of the
   * tensor).
   */
  IndexType dim() const { return m_tri_dim; }
  /**
   * @brief Dimension along the tensor dimension.
   */
  IndexType tdim() const { return m_tensor_size; }
  /**
   * @brief Total number of elements.
   */
  IndexType numel() const { return m_numel; }

  /**
   * @brief Begin iterator.
   */
  auto begin() { return &m_data[0]; }
  /**
   * @brief End iterator.
   */
  auto end() { return &m_data[0] + numel(); }
  /**
   * @brief Const begin iterator.
   */
  auto begin() const { return &m_data[0]; }
  /**
   * @brief Const end iterator.
   */
  auto end() const { return &m_data[0] + numel(); }

 protected:
  /// Dimension of the matrix.
  IndexType m_tri_dim;
  /// Size of the tensor dimension, if applicable.
  IndexType m_tensor_size;
  /// Total number of elements in one slice.
  IndexType m_tri_size;
  /// Total number of elements stored in the matrix.
  IndexType m_numel;
  /// Underlying data storage.
  StorageType m_data;

  /**
   * @brief Helper function to compute the flattened index for a 2D matrix.
   *
   * If `Triangular` is true, it uses a mapping that only stores the upper
   * triangular part of the matrix.
   *
   * @param i Row index.
   * @param j Column index.
   * @return The flattened 1D index in the data array.
   */
  IndexType ij(IndexType i, IndexType j) const {
    if constexpr (Triangular) {
      return (i + j) * (i + j + 1) / 2 + j;
    } else {
      return i * m_tri_dim + j;
    }
  }

  /**
   * @brief Helper function to compute the flattened index for a 3D tensor
   * matrix.
   *
   * @param i Row index.
   * @param j Column index.
   * @param k Tensor dimension index.
   * @return The flattened 1D index in the data array.
   */
  IndexType ijk(IndexType i, IndexType j, IndexType k) const {
    return ij(i, j) + k * m_tri_size;
  }
};

/**
 * @brief A class that represents a tetrahedral matrix or tensor,
 *        with optional support for higher-dimensional tensor-like data.
 *
 * The `TetraTensor` class stores data in either a tetrahedral structure (if
 * `Triangular` is true) or in a cubic structure (if `Triangular` is false).
 * Namely it offers a coalescent representation for data when you know that the
 * indexes of the tensor i, j, k satisfy i + j + k < tri_dim. It can also store
 * fourth-order tensor data based on the template parameters.
 *
 * @tparam Triangular Specifies whether the tensor is tetrahedral (if true).
 * @tparam Tensor Specifies whether the tensor includes additional dimensions.
 * @tparam DataType The data type of elements stored in the tensor.
 * @tparam IndexType The data type for indexing the tensor.
 * @tparam StorageType The container where to save the data. By default an
 * std::vector, other used options are a const pointer, indicating that this is
 * an not-owning view of some data
 */
template <
    bool Triangular,
    bool Tensor,
    typename DataType,
    typename IndexType,
    typename StorageType = std::vector<DataType>>
class TetraTensor {
 public:
  /**
   * @brief Constructor for a non-tensor tetrahedral or cubic matrix.
   *
   * @param tri_dim The dimension of the tetrahedral or cubic matrix.
   *
   * @note This constructor can only be used when `Tensor` is false.
   */
  template <
      typename T = void,
      typename = std::enable_if_t<
          !Tensor && std::is_same_v<StorageType, std::vector<DataType>>,
          T>>
  explicit TetraTensor(IndexType tri_dim)
      : m_tri_dim(tri_dim),
        m_tensor_size(1ULL),
        m_tri_size(
            Triangular ? (tri_dim + 2) * (tri_dim + 1) * tri_dim / 6
                       : tri_dim * tri_dim * tri_dim),
        m_numel(m_tri_size * m_tensor_size),
        m_data(m_tri_size * m_tensor_size) {}

  /**
   * @brief Copy-constructor (almost).
   *
   * This constructor initializes the tensor from the underlying data buffer.
   * Especially usefull for constructing data views (pass the pointer to the
   * data)
   *
   */
  explicit TetraTensor(const StorageType& data, IndexType tri_dim)
      : m_tri_dim(tri_dim),
        m_tensor_size(1ULL),
        m_tri_size(
            Triangular ? (tri_dim + 2) * (tri_dim + 1) * tri_dim / 6
                       : tri_dim * tri_dim * tri_dim),
        m_numel(m_tri_size * m_tensor_size),
        m_data(data) {}

  /**
   * @brief Constructor for a tensor-like tetrahedral or cubic matrix.
   *
   * @param tri_dim The dimension of the tetrahedral or cubic matrix.
   * @param tensor_size The size of the extra tensor dimension.
   *
   * @note This constructor can only be used when `Tensor` is true.
   */
  template <
      typename T = void,
      typename = std::enable_if_t<
          Tensor && std::is_same_v<StorageType, std::vector<DataType>>,
          T>>
  explicit TetraTensor(IndexType tri_dim, IndexType tensor_size)
      : m_tri_dim(tri_dim),
        m_tensor_size(tensor_size),
        m_tri_size(
            Triangular ? (tri_dim + 2) * (tri_dim + 1) * tri_dim / 6
                       : tri_dim * tri_dim * tri_dim),
        m_numel(m_tri_size * m_tensor_size),
        m_data(m_tri_size * m_tensor_size) {}

  /**
   * @brief Accessor for non-tensor tetrahedral or cubic matrix (const version).
   *
   * @param i First index.
   * @param j Second index.
   * @param k Third index.
   * @return The element at position `(i, j, k)`.
   */
  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  const DataType& operator()(IndexType i, IndexType j, IndexType k) const {
    return m_data[ijk(i, j, k)];
  }

  /**
   * @brief Accessor for tensor-like tetrahedral or cubic matrix (const
   * version).
   *
   * @param i First index.
   * @param j Second index.
   * @param k Third index.
   * @param l Tensor dimension index.
   * @return The element at position `(i, j, k, l)`.
   */
  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  const DataType& operator()(
      IndexType i, IndexType j, IndexType k, IndexType l) const {
    return m_data[ijkl(i, j, k, l)];
  }

  /**
   * @brief Mutator for non-tensor tetrahedral or cubic matrix.
   *
   * @param i First index.
   * @param j Second index.
   * @param k Third index.
   * @return A reference to the element at position `(i, j, k)`.
   */
  template <
      typename T = void,
      typename = std::enable_if_t<
          !Tensor && std::is_same_v<StorageType, std::vector<DataType>>,
          T>>
  DataType& operator()(IndexType i, IndexType j, IndexType k) {
    return m_data[ijk(i, j, k)];
  }

  /**
   * @brief Mutator for tensor-like tetrahedral or cubic matrix.
   *
   * @param i First index.
   * @param j Second index.
   * @param k Third index.
   * @param l Tensor dimension index.
   * @return A reference to the element at position `(i, j, k, l)`.
   */
  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  DataType& operator()(IndexType i, IndexType j, IndexType k, IndexType l) {
    return m_data[ijkl(i, j, k, l)];
  }

  /**
   * @brief Dimension n of the \f$n \times n\f$ matrix (or one slice of the
   * tensor).
   */
  IndexType dim() const { return m_tri_dim; }
  /**
   * @brief Dimension along the tensor dimension.
   */
  IndexType tdim() const { return m_tensor_size; }
  /**
   * @brief Total number of elements.
   */
  IndexType numel() const { return m_numel; }

  /**
   * @brief Begin iterator.
   */
  auto begin() { return &m_data[0]; }
  /**
   * @brief End iterator.
   */
  auto end() { return &m_data[0] + numel(); }
  /**
   * @brief Const begin iterator.
   */
  auto begin() const { return &m_data[0]; }
  /**
   * @brief Const end iterator.
   */
  auto end() const { return &m_data[0] + numel(); }

 protected:
  /// Dimension of the matrix.
  IndexType m_tri_dim;
  /// Size of the tensor dimension.
  IndexType m_tensor_size;
  /// Total number of elements in one slice.
  IndexType m_tri_size;
  /// Total number of elements stored.
  IndexType m_numel;
  /// Data storage.
  StorageType m_data;

  /**
   * @brief Helper function to compute the flattened index for a 3D tetrahedral
   * or cubic matrix.
   *
   * @param i First index.
   * @param j Second index.
   * @param k Third index.
   * @return The flattened 1D index.
   */
  IndexType ijk(IndexType i, IndexType j, IndexType k) const {
    if constexpr (Triangular) {
      const IndexType j_k = j + k;
      const IndexType i_j_k = i + j_k;
      return i_j_k * (i_j_k + 1) * (i_j_k + 2) / 6 + j_k * (j_k + 1) / 2 + k;
    } else {
      return (k * m_tri_dim + i) * m_tri_dim + j;
    }
  }

  /**
   * @brief Helper function to compute the flattened index for a 4D tensor
   * matrix.
   *
   * @param i First index.
   * @param j Second index.
   * @param k Third index.
   * @param l Tensor dimension index.
   * @return The flattened 1D index.
   */
  IndexType ijkl(IndexType i, IndexType j, IndexType k, IndexType l) const {
    return ijk(i, j, k) + l * m_tri_size;
  }
};

template <std::size_t Dim, bool Simplex, typename DataType, typename IndexType>
using SimplexDataView = std::conditional_t<
    Dim == 2,
    TriMatrix<Simplex, false, DataType, IndexType, const DataType*>,
    std::conditional_t<
        Dim == 3,
        TetraTensor<Simplex, false, DataType, IndexType, const DataType*>,
        std::conditional_t<Dim == 1, const DataType*, void>>>;

}  // namespace datastructure
}  // namespace vulpes

#endif  // VULPES_DATASTRUCTURE_TENSOR_HPP_
