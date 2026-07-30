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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_UTILS_EIGEN_HPP_
#define VULPES_UTILS_EIGEN_HPP_

#include <iostream>

#include <Eigen/Dense>

///////////////////////////////////////////////////////////////////////////////
// SymMat
///////////////////////////////////////////////////////////////////////////////

// forward declaration
namespace EigenVulpes {
template <Eigen::Index CrossId, class ArgType>
class SymMat;
}  // namespace EigenVulpes

namespace Eigen {
namespace internal {
template <Eigen::Index CrossId, class ArgType>
struct traits<EigenVulpes::SymMat<CrossId, ArgType>> {
  typedef Eigen::Dense StorageKind;
  typedef Eigen::MatrixXpr XprKind;
  typedef typename ArgType::StorageIndex StorageIndex;
  typedef typename ArgType::Scalar Scalar;
  enum {
    Flags = Eigen::ColMajor,
    RowsAtCompileTime = ArgType::RowsAtCompileTime,
    ColsAtCompileTime = ArgType::RowsAtCompileTime,
    MaxRowsAtCompileTime = ArgType::MaxRowsAtCompileTime,
    MaxColsAtCompileTime = ArgType::MaxRowsAtCompileTime
  };
};
}  // namespace internal
}  // namespace Eigen

namespace Eigen {
namespace internal {
template <Eigen::Index CrossId, typename ArgType>
struct evaluator<EigenVulpes::SymMat<CrossId, ArgType>>
    : evaluator_base<EigenVulpes::SymMat<CrossId, ArgType>> {
  typedef EigenVulpes::SymMat<CrossId, ArgType> XprType;
  typedef typename nested_eval<ArgType, XprType::ColsAtCompileTime>::type
      ArgTypeNested;
  typedef remove_all_t<ArgTypeNested> ArgTypeNestedCleaned;
  typedef typename XprType::CoeffReturnType CoeffReturnType;

  enum {
    CoeffReadCost = evaluator<ArgTypeNestedCleaned>::CoeffReadCost,
    Flags = Eigen::ColMajor
  };

  explicit evaluator(const XprType& xpr)
      : m_argImpl(xpr.m_arg), m_rows(xpr.rows()) {}

  CoeffReturnType coeff(Index row, Index col) const {
    if (row == CrossId) {
      if (col == CrossId) {
        return m_argImpl.coeff(CrossId);
      }
      return m_argImpl.coeff(col) / 2.0;
    } else if (col == CrossId) {
      return m_argImpl.coeff(row) / 2.0;
    } else {
      return 0.0;
    }
  }

  evaluator<ArgTypeNestedCleaned> m_argImpl;
  const Index m_rows;
};
}  // namespace internal
}  // namespace Eigen

namespace EigenVulpes {

/**
 * @brief Eigen expression representing a rank-1-derived symmetric matrix.
 *
 * Given a column vector `arg`, `SymMat<CrossId, ArgType>` is a square Eigen
 * expression where row/column `CrossId` holds `arg`'s coefficients (halved
 * off the diagonal) and all other entries are zero.
 *
 * @tparam CrossId Row/column index that carries the vector's coefficients.
 * @tparam ArgType Eigen type of the underlying column vector.
 */
template <Eigen::Index CrossId, class ArgType>
class SymMat : public Eigen::MatrixBase<SymMat<CrossId, ArgType>> {
 public:
  explicit SymMat(const ArgType& arg) : m_arg(arg) {
    EIGEN_STATIC_ASSERT(
        ArgType::ColsAtCompileTime == 1,
        YOU_TRIED_CALLING_A_VECTOR_METHOD_ON_A_MATRIX);
  }

  typedef typename Eigen::internal::ref_selector<SymMat>::type Nested;

  typedef Eigen::Index Index;
  Index rows() const { return m_arg.rows(); }
  Index cols() const { return m_arg.rows(); }

  typedef typename Eigen::internal::ref_selector<ArgType>::type ArgTypeNested;
  ArgTypeNested m_arg;
};

/**
 * @brief Build a SymMat expression from a column vector.
 * @tparam CrossId Row/column index that carries the vector's coefficients.
 * @tparam ArgType Eigen type of the underlying column vector.
 * @param arg The column vector to wrap.
 * @return A SymMat<CrossId, ArgType> expression over `arg`.
 */
template <Eigen::Index CrossId, class ArgType>
SymMat<CrossId, ArgType> makeSymMat(const Eigen::MatrixBase<ArgType>& arg) {
  return SymMat<CrossId, ArgType>(arg.derived());
}
}  // namespace EigenVulpes

///////////////////////////////////////////////////////////////////////////////
// RowMat
///////////////////////////////////////////////////////////////////////////////

// forward declaration
namespace EigenVulpes {
template <Eigen::Index RowId, class ArgType>
class RowMat;
}  // namespace EigenVulpes

namespace Eigen {
namespace internal {
template <Eigen::Index RowId, class ArgType>
struct traits<EigenVulpes::RowMat<RowId, ArgType>> {
  typedef Eigen::Dense StorageKind;
  typedef Eigen::MatrixXpr XprKind;
  typedef typename ArgType::StorageIndex StorageIndex;
  typedef typename ArgType::Scalar Scalar;
  enum {
    Flags = Eigen::ColMajor,
    RowsAtCompileTime = ArgType::RowsAtCompileTime,
    ColsAtCompileTime = ArgType::RowsAtCompileTime,
    MaxRowsAtCompileTime = ArgType::MaxRowsAtCompileTime,
    MaxColsAtCompileTime = ArgType::MaxRowsAtCompileTime
  };
};
}  // namespace internal
}  // namespace Eigen

namespace Eigen {
namespace internal {
template <Eigen::Index RowId, typename ArgType>
struct evaluator<EigenVulpes::RowMat<RowId, ArgType>>
    : evaluator_base<EigenVulpes::RowMat<RowId, ArgType>> {
  typedef EigenVulpes::RowMat<RowId, ArgType> XprType;
  typedef typename nested_eval<ArgType, XprType::ColsAtCompileTime>::type
      ArgTypeNested;
  typedef remove_all_t<ArgTypeNested> ArgTypeNestedCleaned;
  typedef typename XprType::CoeffReturnType CoeffReturnType;

  enum {
    CoeffReadCost = evaluator<ArgTypeNestedCleaned>::CoeffReadCost,
    Flags = Eigen::ColMajor
  };

  explicit evaluator(const XprType& xpr)
      : m_argImpl(xpr.m_arg), m_rows(xpr.rows()) {}

  CoeffReturnType coeff(Index row, Index col) const {
    if (row == RowId) {
      return m_argImpl.coeff(col);
    } else {
      return 0.0;
    }
  }

  evaluator<ArgTypeNestedCleaned> m_argImpl;
  const Index m_rows;
};
}  // namespace internal
}  // namespace Eigen

namespace EigenVulpes {

/**
 * @brief Eigen expression representing a vector inserted as one matrix row.
 *
 * Given a column vector `arg`, `RowMat<RowId, ArgType>` is a square Eigen
 * expression where row `RowId` holds `arg`'s coefficients and all other
 * entries are zero.
 *
 * @tparam RowId Row index that carries the vector's coefficients.
 * @tparam ArgType Eigen type of the underlying column vector.
 */
template <Eigen::Index RowId, class ArgType>
class RowMat : public Eigen::MatrixBase<RowMat<RowId, ArgType>> {
 public:
  explicit RowMat(const ArgType& arg) : m_arg(arg) {
    EIGEN_STATIC_ASSERT(
        ArgType::ColsAtCompileTime == 1,
        YOU_TRIED_CALLING_A_VECTOR_METHOD_ON_A_MATRIX);
  }

  typedef typename Eigen::internal::ref_selector<RowMat>::type Nested;

  typedef Eigen::Index Index;
  Index rows() const { return m_arg.rows(); }
  Index cols() const { return m_arg.rows(); }

  typedef typename Eigen::internal::ref_selector<ArgType>::type ArgTypeNested;
  ArgTypeNested m_arg;
};

/**
 * @brief Build a RowMat expression from a column vector.
 * @tparam RowId Row index that carries the vector's coefficients.
 * @tparam ArgType Eigen type of the underlying column vector.
 * @param arg The column vector to wrap.
 * @return A RowMat<RowId, ArgType> expression over `arg`.
 */
template <Eigen::Index RowId, class ArgType>
RowMat<RowId, ArgType> makeRowMat(const Eigen::MatrixBase<ArgType>& arg) {
  return RowMat<RowId, ArgType>(arg.derived());
}
}  // namespace EigenVulpes

///////////////////////////////////////////////////////////////////////////////
// OneComponentVector
///////////////////////////////////////////////////////////////////////////////

namespace EigenVulpes {
template <Eigen::Index Idx, typename Scalar_, Eigen::Index Size_>
class OneComponentVector;
}

namespace Eigen {
namespace internal {
template <Eigen::Index Idx, typename Scalar_, Eigen::Index Size_>
struct traits<EigenVulpes::OneComponentVector<Idx, Scalar_, Size_>> {
  using Scalar = Scalar_;
  using StorageIndex = Eigen::Index;
  using StorageKind = Eigen::Dense;
  using XprKind = Eigen::MatrixXpr;

  enum {
    RowsAtCompileTime = Size_,
    ColsAtCompileTime = 1,
    MaxRowsAtCompileTime = Size_,
    MaxColsAtCompileTime = 1,
    Flags = Eigen::ColMajor | Eigen::PacketAccessBit
  };
};

}  // namespace internal
}  // namespace Eigen

namespace Eigen {
namespace internal {
template <Eigen::Index Idx, typename Scalar_, Eigen::Index Size_>
struct evaluator<EigenVulpes::OneComponentVector<Idx, Scalar_, Size_>>
    : evaluator_base<EigenVulpes::OneComponentVector<Idx, Scalar_, Size_>> {
  using XprType = EigenVulpes::OneComponentVector<Idx, Scalar_, Size_>;
  using CoeffReturnType = Scalar_;

  enum {
    CoeffReadCost = NumTraits<Scalar_>::ReadCost,
    Flags = Eigen::ColMajor
  };

  explicit evaluator(const XprType& xpr) : m_value(xpr.value()) {}

  EIGEN_STRONG_INLINE Scalar_ coeff(Index row, Index col = 0) const {
    EIGEN_UNUSED_VARIABLE(col);
    return row == Idx ? m_value : Scalar_(0);
  }

  Scalar_ m_value;
};
}  // namespace internal
}  // namespace Eigen

namespace EigenVulpes {
/**
 * @brief Eigen expression for a vector with a single non-zero component.
 *
 * `OneComponentVector<Idx, Scalar_, Size_>` is a `Size_`-length column
 * vector that is zero everywhere except at index `Idx`, which holds a
 * configurable value.
 *
 * @tparam Idx Index of the non-zero component (must satisfy
 *         `0 <= Idx < Size_`).
 * @tparam Scalar_ Scalar type of the vector.
 * @tparam Size_ Length of the vector.
 */
template <Eigen::Index Idx, typename Scalar_, Eigen::Index Size_>
class OneComponentVector
    : public Eigen::MatrixBase<OneComponentVector<Idx, Scalar_, Size_>> {
 public:
  EIGEN_STATIC_ASSERT(Idx >= 0 && Idx < Size_, INDEX_OUT_OF_BOUNDS);

  using Scalar = Scalar_;
  using Index = Eigen::Index;
  using Base = Eigen::MatrixBase<OneComponentVector<Idx, Scalar_, Size_>>;
  using Nested =
      typename Eigen::internal::ref_selector<OneComponentVector>::type;

  explicit OneComponentVector(Scalar value = Scalar(1)) : m_value(value) {}

  Index rows() const { return Size_; }
  Index cols() const { return 1; }

  Scalar coeff(Index row, Index col = 0) const {
    EIGEN_UNUSED_VARIABLE(col);
    return row == Idx ? m_value : Scalar(0);
  }

  Scalar value() const { return m_value; }

 private:
  Scalar m_value;
};
}  // namespace EigenVulpes

///////////////////////////////////////////////////////////////////////////////

namespace EigenVulpes {
/**
 * @brief View a dense Eigen matrix/vector as a mutable Eigen::Map.
 * @tparam Derived Concrete Eigen type of `mat`.
 * @param mat The matrix/vector to map (must not be a temporary).
 * @return An Eigen::Map sharing storage with `mat`.
 */
template <typename Derived>
auto toMap(Eigen::MatrixBase<Derived>& mat) {
  return Eigen::Map<Eigen::Matrix<
      typename Derived::Scalar, Derived::RowsAtCompileTime,
      Derived::ColsAtCompileTime>>(
      mat.derived().data(), mat.rows(), mat.cols());
}

/**
 * @brief View a dense Eigen matrix/vector as a read-only Eigen::Map.
 * @tparam Derived Concrete Eigen type of `mat`.
 * @param mat The matrix/vector to map.
 * @return A const Eigen::Map sharing storage with `mat`.
 */
template <typename Derived>
auto toConstMap(const Eigen::MatrixBase<Derived>& mat) {
  return Eigen::Map<const Eigen::Matrix<
      typename Derived::Scalar, Derived::RowsAtCompileTime,
      Derived::ColsAtCompileTime>>(
      mat.derived().data(), mat.rows(), mat.cols());
}

/**
 * @brief Compare two dense matrices for approximate equality.
 *
 * Matrices are considered equal if their dimensions match and the norm of
 * their difference is within `tolerance` of the second matrix's norm. On
 * mismatch, a diagnostic message is printed to stdout.
 *
 * @param mat1 First matrix.
 * @param mat2 Second (reference) matrix.
 * @param tolerance Relative tolerance applied to `mat2`'s norm.
 * @return true if the matrices match in size and are numerically close.
 */
inline bool compareEigenMatrices(
    const Eigen::MatrixXd& mat1,
    const Eigen::MatrixXd& mat2,
    const double tolerance = 1e-12) {
  if (mat1.rows() != mat2.rows() || mat1.cols() != mat2.cols()) {
    std::cout << "Matrix sizes do not match: (" << mat1.rows() << ","
              << mat1.cols() << ") vs (" << mat2.rows() << "," << mat2.cols()
              << ")" << std::endl;
    return false;
  }

  double norm_diff = (mat1 - mat2).norm();
  double norm_ref = mat2.norm();

  bool result = norm_diff < tolerance * (norm_ref + 1.0);

  if (!result) {
    std::cout << "Matrix comparison failed: ||diff||=" << norm_diff
              << ", ||ref||=" << norm_ref << ", tolerance=" << tolerance
              << std::endl;
  }

  return result;
}

/**
 * @brief Compare two dense vectors for approximate equality.
 *
 * Vectors are considered equal if their sizes match and the norm of their
 * difference is within `tolerance` of the second vector's norm. On mismatch,
 * a diagnostic message is printed to stdout.
 *
 * @param vec1 First vector.
 * @param vec2 Second (reference) vector.
 * @param tolerance Relative tolerance applied to `vec2`'s norm.
 * @return true if the vectors match in size and are numerically close.
 */
inline bool compareEigenVectors(
    const Eigen::VectorXd& vec1,
    const Eigen::VectorXd& vec2,
    const double tolerance = 1e-12) {
  if (vec1.size() != vec2.size()) {
    std::cout << "Vector sizes do not match: " << vec1.size() << " vs "
              << vec2.size() << std::endl;
    return false;
  }

  double norm_diff = (vec1 - vec2).norm();
  double norm_ref = vec2.norm();

  bool result = norm_diff < tolerance * (norm_ref + 1.0);

  if (!result) {
    std::cout << "Vector comparison failed: ||diff||=" << norm_diff
              << ", ||ref||=" << norm_ref << ", tolerance=" << tolerance
              << std::endl;
  }

  return result;
}

}  // namespace EigenVulpes

#endif  // VULPES_UTILS_EIGEN_HPP_
