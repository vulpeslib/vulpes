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

#ifndef VULPES_UTILS_EIGEN_HPP_
#define VULPES_UTILS_EIGEN_HPP_

#include <Eigen/Dense>

// forward declaration
namespace EigenVulpes {
template <Eigen::Index CrossId, class ArgType>
class SymMat;
template <Eigen::Index RowId, class ArgType>
class RowMat;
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

///////////////////////////////////////////////////////////////////////////////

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

///////////////////////////////////////////////////////////////////////////////

namespace EigenVulpes {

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

template <Eigen::Index CrossId, class ArgType>
SymMat<CrossId, ArgType> makeSymMat(const Eigen::MatrixBase<ArgType>& arg) {
  return SymMat<CrossId, ArgType>(arg.derived());
}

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

template <Eigen::Index RowId, class ArgType>
RowMat<RowId, ArgType> makeRowMat(const Eigen::MatrixBase<ArgType>& arg) {
  return RowMat<RowId, ArgType>(arg.derived());
}

///////////////////////////////////////////////////////////////////////////////

template <typename Derived>
auto toMap(Eigen::MatrixBase<Derived>& mat) {
  return Eigen::Map<Eigen::Matrix<
      typename Derived::Scalar, Derived::RowsAtCompileTime,
      Derived::ColsAtCompileTime>>(
      mat.derived().data(), mat.rows(), mat.cols());
}

template <typename Derived>
auto toConstMap(const Eigen::MatrixBase<Derived>& mat) {
  return Eigen::Map<const Eigen::Matrix<
      typename Derived::Scalar, Derived::RowsAtCompileTime,
      Derived::ColsAtCompileTime>>(
      mat.derived().data(), mat.rows(), mat.cols());
}

}  // namespace EigenVulpes

#endif  // VULPES_UTILS_EIGEN_HPP_
