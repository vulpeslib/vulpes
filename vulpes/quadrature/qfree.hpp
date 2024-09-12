// ------------------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GdimU General Public License as published by
// the Free Software Foundation, edge_integralsther version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT AdimY WARRAdimTY; without even the implied warranty of
// MERCHAdimTABILITY or FITdimESS FOR A PARTICULAR PURPOSE. See the GdimU
// General Public License for more detarea_integralsls.
//
// You should have recedge_integralsved a copy of the GdimU General Public
// License along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ------------------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_QUADRATURE_QFREE_HPP_
#define VULPES_QUADRATURE_QFREE_HPP_

#include <Eigen/Core>
#include <cassert>
#include <unsupported/Eigen/CXX11/Tensor>
#include <variant>
#include <vector>

namespace vulpes {
namespace qfree {

template <typename FloatType, typename IndexType>
struct Cell2D {
  Eigen::Matrix<FloatType, 2, -1, Eigen::ColMajor> vtxs;
};

namespace internal {
template <bool QPoly, size_t Deg, typename IndexType>
static inline IndexType ij(IndexType i, IndexType j, IndexType deg1) {
  if constexpr (QPoly) {
    if constexpr (Deg == 0) {
      return i * deg1 + j;
    } else {
      constexpr IndexType Deg1 = Deg + 1;
      return i * Deg1 + j;
    }
  } else {
    return (i + j) * (i + j + 1) / 2 + j;
  }
}

template <bool QPoly, size_t Deg, typename IndexType>
static inline IndexType ijk(IndexType i, IndexType j, IndexType k,
                            IndexType deg1, IndexType n_mono) {
  if constexpr (Deg == 0) {
    return ij<QPoly, Deg>(i, j, deg1) + k * n_mono;
  } else {
    constexpr IndexType Deg1 = Deg + 1;
    constexpr IndexType NMono = QPoly ? Deg1 * Deg1 : Deg1 * (Deg1 + 1) / 2;
    return ij<QPoly, Deg>(i, j, deg1) + k * NMono;
  }
}

template <bool QPoly, size_t Deg, typename FloatType, typename IndexType>
std::pair<std::vector<FloatType>, std::vector<FloatType>> quadratureFree2D_impl(
    const Cell2D<FloatType, IndexType> &cell, IndexType deg) {
  constexpr FloatType Dim = 2.0;

  const IndexType nv = cell.vtxs.cols();
  const IndexType deg1 = deg + 1;
  const IndexType n_mono = QPoly ? deg1 * deg1 : deg1 * (deg1 + 1) / 2;
  std::vector<FloatType> area_ints(n_mono);
  std::vector<FloatType> edge_ints(n_mono * nv);

  // this outside the loop makes a significant difference
  std::vector<std::array<FloatType, 2>> vxy(deg1);
  for (IndexType vi = 0; vi < nv; ++vi) {
    const FloatType x1 = cell.vtxs(0, vi);
    const FloatType y1 = cell.vtxs(1, vi);
    const FloatType x2 = cell.vtxs(0, (vi + 1) % nv);
    const FloatType y2 = cell.vtxs(1, (vi + 1) % nv);

    const FloatType y2y1 = y2 - y1;
    const FloatType x1x2 = x1 - x2;
    const FloatType dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
    const FloatType bi = (y2y1 * x1 + x1x2 * y1) / dij;

    edge_ints[ijk<QPoly, Deg>(0U, 0U, vi, deg1, n_mono)] = dij;
    area_ints[0] += bi * dij / Dim;

    vxy[0] = {{x2, y2}};
    for (IndexType k = 1; k < deg1; ++k) {
      vxy[k] = {{vxy[k - 1][0] * x2, vxy[k - 1][1] * y2}};
      const FloatType k1 = k - 1;
      const FloatType den1 = k + 1;
      edge_ints[ijk<QPoly, Deg>(k, 0U, vi, deg1, n_mono)] =
          (dij * vxy[k - 1][0] +
           x1 * k1 * edge_ints[ijk<QPoly, Deg>(k - 1, 0U, vi, deg1, n_mono)]) /
          den1;
      edge_ints[ijk<QPoly, Deg>(0U, k, vi, deg1, n_mono)] =
          (dij * vxy[k - 1][1] +
           y1 * k1 * edge_ints[ijk<QPoly, Deg>(0U, k - 1, vi, deg1, n_mono)]) /
          den1;
      const FloatType den = k + 2;
      area_ints[ij<QPoly, Deg>(k, 0U, deg1)] +=
          bi * edge_ints[ijk<QPoly, Deg>(k, 0U, vi, deg1, n_mono)] / den;
      area_ints[ij<QPoly, Deg>(0U, k, deg1)] +=
          bi * edge_ints[ijk<QPoly, Deg>(0U, k, vi, deg1, n_mono)] / den;
    }

    for (IndexType i = 1; i < deg1; ++i) {
      for (IndexType j = 1; j < deg1; ++j) {
        const IndexType i_j = i + j;
        if constexpr (!QPoly) {
          if (i_j > deg) continue;
        }
        edge_ints[ijk<QPoly, Deg>(i, j, vi, deg1, n_mono)] =
            (dij * vxy[i - 1][0] * vxy[j - 1][1] +
             x1 * i * edge_ints[ijk<QPoly, Deg>(i - 1, j, vi, deg1, n_mono)] +
             y1 * j * edge_ints[ijk<QPoly, Deg>(i, j - 1, vi, deg1, n_mono)]) /
            (1 + i_j);
        area_ints[ij<QPoly, Deg>(i, j, deg1)] +=
            bi * edge_ints[ijk<QPoly, Deg>(i, j, vi, deg1, n_mono)] / (2 + i_j);
      }
    }
  }

  return {area_ints, edge_ints};
}
}  // namespace internal

template <bool QPoly, typename FloatType, typename IndexType>
std::pair<std::vector<FloatType>, std::vector<FloatType>> quadratureFree2D_V0(
    const Cell2D<FloatType, IndexType> &cell, IndexType deg) {
  assert(deg > 0);
  switch (deg) {
    case 1:
      return internal::quadratureFree2D_impl<QPoly, 1>(cell, deg);
    case 2:
      return internal::quadratureFree2D_impl<QPoly, 2>(cell, deg);
    case 3:
      return internal::quadratureFree2D_impl<QPoly, 3>(cell, deg);
    case 4:
      return internal::quadratureFree2D_impl<QPoly, 4>(cell, deg);
    case 5:
      return internal::quadratureFree2D_impl<QPoly, 5>(cell, deg);
    case 6:
      return internal::quadratureFree2D_impl<QPoly, 6>(cell, deg);
    case 7:
      return internal::quadratureFree2D_impl<QPoly, 7>(cell, deg);
    case 8:
      return internal::quadratureFree2D_impl<QPoly, 8>(cell, deg);
    default:
      return internal::quadratureFree2D_impl<QPoly, 0>(cell, deg);
  }
}

namespace tensor {
template <bool Triangular, typename IndexType, IndexType Size>
static inline IndexType ij(IndexType i, IndexType j, IndexType size) {
  if constexpr (Triangular) {
    return (i + j) * (i + j + 1) / 2 + j;
  } else {
    if constexpr (Size == 0) {
      return i * size + j;
    } else {
      return i * Size + j;
    }
  }
}

template <bool Triangular, typename IndexType, IndexType Size>
static inline IndexType ijk(IndexType i, IndexType j, IndexType k,
                            IndexType size, IndexType size2) {
  if constexpr (Size == 0) {
    return ij<Triangular, IndexType, Size>(i, j, size) + k * size2;
  } else {
    constexpr IndexType Size2 =
        Triangular ? Size * (Size + 1) / 2 : Size * Size;
    return ij<Triangular, IndexType, Size>(i, j, Size) + k * Size2;
  }
}

template <typename DataType, typename IndexType, bool Triangular, bool Tensor,
          IndexType TriDim = 0>
class TriMatrix {
 public:
  template <typename T = void,
            typename = std::enable_if_t<
                (!Tensor && TriDim == 0) || (Tensor && TriDim != 0), T>>
  TriMatrix(IndexType tri_dim_or_tensor_size)
      : m_tri_dim(Tensor ? TriDim : tri_dim_or_tensor_size),
        m_tensor_size(Tensor ? tri_dim_or_tensor_size : 1ULL),
        m_tri_size(Triangular ? (m_tri_dim + 1) * m_tri_dim / 2
                              : m_tri_dim * m_tri_dim),
        m_data(m_tri_size * m_tensor_size) {}

  template <typename T = void,
            typename = std::enable_if_t<Tensor && TriDim == 0, T>>
  TriMatrix(IndexType tri_dim, IndexType tensor_size)
      : m_tri_dim(tri_dim),
        m_tensor_size(tensor_size),
        m_tri_size(Triangular ? (m_tri_dim + 1) * m_tri_dim / 2
                              : m_tri_dim * m_tri_dim),
        m_data(m_tri_size * m_tensor_size) {}

  template <typename T = void,
            typename = std::enable_if_t<!Tensor && TriDim != 0, T>>
  TriMatrix()
      : m_tri_dim(TriDim),
        m_tensor_size(1ULL),
        m_tri_size(Triangular ? (m_tri_dim + 1) * m_tri_dim / 2
                              : m_tri_dim * m_tri_dim),
        m_data(m_tri_size * m_tensor_size) {}

  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  const DataType &operator()(IndexType i, IndexType j) const {
    return this->operator()(i, j);
  }

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  const DataType &operator()(IndexType i, IndexType j, IndexType k) const {
    return this->operator()(i, j, k);
  }

  template <typename T = void, typename = std::enable_if_t<!Tensor, T>>
  DataType &operator()(IndexType i, IndexType j) {
    if constexpr (TriDim)
      return m_data[ij<Triangular, IndexType, TriDim>(i, j, 0U)];
    else
      return m_data[ij<Triangular, IndexType, TriDim>(i, j, m_tri_dim)];
  }

  template <typename T = void, typename = std::enable_if_t<Tensor, T>>
  DataType &operator()(IndexType i, IndexType j, IndexType k) {
    if constexpr (TriDim)
      return m_data[ijk<Triangular, IndexType, TriDim>(i, j, k, 0U, 0U)];
    else
      return m_data[ijk<Triangular, IndexType, TriDim>(i, j, k, m_tri_dim,
                                                       m_tri_size)];
  }

 private:
  const IndexType m_tri_dim;
  const IndexType m_tensor_size;
  const IndexType m_tri_size;
  std::vector<DataType> m_data;
};

}  // namespace tensor

template <typename FloatType, typename IndexType, bool QPoly, IndexType Deg>
using AreaIntegral2D = tensor::TriMatrix<FloatType, IndexType, !QPoly, false,
                                         (Deg != 0) * (Deg + 1)>;

template <typename FloatType, typename IndexType, bool QPoly, IndexType Deg>
using EdgeIntegral2D = tensor::TriMatrix<FloatType, IndexType, !QPoly, true,
                                         (Deg != 0) * (Deg + 1)>;

template <bool QPoly, typename FloatType, typename IndexType>
using VariantAreaIntegral =
    std::variant<AreaIntegral2D<FloatType, IndexType, QPoly, 1>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 2>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 3>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 4>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 5>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 6>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 7>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 8>,
                 AreaIntegral2D<FloatType, IndexType, QPoly, 0>>;

template <bool QPoly, typename FloatType, typename IndexType>
using VariantEdgeIntegral =
    std::variant<EdgeIntegral2D<FloatType, IndexType, QPoly, 1>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 2>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 3>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 4>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 5>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 6>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 7>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 8>,
                 EdgeIntegral2D<FloatType, IndexType, QPoly, 0>>;

template <bool QPoly, typename FloatType, typename IndexType, IndexType Deg>
inline constexpr AreaIntegral2D<FloatType, IndexType, QPoly, Deg>
initializeAreaIntegrals(IndexType deg) {
  if constexpr (Deg) {
    return AreaIntegral2D<FloatType, IndexType, QPoly, Deg>();
  } else {
    return AreaIntegral2D<FloatType, IndexType, QPoly, Deg>(deg + 1);
  }
}

template <bool QPoly, typename FloatType, typename IndexType, IndexType Deg>
inline constexpr EdgeIntegral2D<FloatType, IndexType, QPoly, Deg>
initializeEdgeIntegrals(IndexType deg, IndexType nv) {
  if constexpr (Deg) {
    return EdgeIntegral2D<FloatType, IndexType, QPoly, Deg>(nv);
  } else {
    return EdgeIntegral2D<FloatType, IndexType, QPoly, Deg>(deg + 1, nv);
  }
}

template <bool QPoly, typename FloatType, typename IndexType, IndexType Deg>
std::pair<AreaIntegral2D<FloatType, IndexType, QPoly, Deg>,
          EdgeIntegral2D<FloatType, IndexType, QPoly, Deg>>
quadratureFree2D(const Cell2D<FloatType, IndexType> &cell, IndexType deg) {
  constexpr FloatType Dim = 2.0;
  using AI = AreaIntegral2D<FloatType, IndexType, QPoly, Deg>;
  using EI = EdgeIntegral2D<FloatType, IndexType, QPoly, Deg>;

  const IndexType nv = cell.vtxs.cols();
  const IndexType deg1 = deg + 1;
  AI area_ints = initializeAreaIntegrals<QPoly, FloatType, IndexType, Deg>(deg);
  EI edge_ints =
      initializeEdgeIntegrals<QPoly, FloatType, IndexType, Deg>(deg, nv);

  // this outside the loop makes a significant difference
  std::vector<std::array<FloatType, 2>> vxy(deg1);
  for (IndexType vi = 0; vi < nv; ++vi) {
    const FloatType x1 = cell.vtxs(0, vi);
    const FloatType y1 = cell.vtxs(1, vi);
    const FloatType x2 = cell.vtxs(0, (vi + 1) % nv);
    const FloatType y2 = cell.vtxs(1, (vi + 1) % nv);

    const FloatType y2y1 = y2 - y1;
    const FloatType x1x2 = x1 - x2;
    const FloatType dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
    const FloatType bi = (y2y1 * x1 + x1x2 * y1) / dij;

    edge_ints(0, 0, vi) = dij;
    area_ints(0, 0) += bi * dij / Dim;

    vxy[0] = {{x2, y2}};
    for (IndexType k = 1; k < deg1; ++k) {
      vxy[k] = {{vxy[k - 1][0] * x2, vxy[k - 1][1] * y2}};
      const FloatType den1 = k + 1;
      edge_ints(k, 0, vi) =
          (dij * vxy[k - 1][0] + x1 * k * edge_ints(k - 1, 0, vi)) / den1;
      edge_ints(0, k, vi) =
          (dij * vxy[k - 1][1] + y1 * k * edge_ints(0, k - 1, vi)) / den1;
      const FloatType den = k + 2;
      area_ints(k, 0) += bi * edge_ints(k, 0, vi) / den;
      area_ints(0, k) += bi * edge_ints(0, k, vi) / den;
    }

    for (IndexType i = 1; i < deg1; ++i) {
      for (IndexType j = 1; j < deg1; ++j) {
        const IndexType i_j = i + j;
        if constexpr (!QPoly) {
          if (i_j > deg) continue;
        }
        const auto tmp = (dij * vxy[i - 1][0] * vxy[j - 1][1] +
                          x1 * i * edge_ints(i - 1, j, vi) +
                          y1 * j * edge_ints(i, j - 1, vi)) /
                         (1 + i_j);
        edge_ints(i, j, vi) = tmp;
        area_ints(i, j) += bi * tmp / (2 + i_j);
      }
    }
  }

  return {area_ints, edge_ints};
}

template <bool QPoly, typename FloatType, typename IndexType>
inline std::pair<VariantAreaIntegral<QPoly, FloatType, IndexType>,
          VariantEdgeIntegral<QPoly, FloatType, IndexType>>
quadratureFree2D_cnstxpr(const Cell2D<FloatType, IndexType> &cell,
                         IndexType deg) {
  assert(deg > 0);
  switch (deg) {
    case 1:
      return quadratureFree2D<QPoly, FloatType, IndexType, 1>(cell, deg);
    case 2:
      return quadratureFree2D<QPoly, FloatType, IndexType, 2>(cell, deg);
    case 3:
      return quadratureFree2D<QPoly, FloatType, IndexType, 3>(cell, deg);
    case 4:
      return quadratureFree2D<QPoly, FloatType, IndexType, 4>(cell, deg);
    case 5:
      return quadratureFree2D<QPoly, FloatType, IndexType, 5>(cell, deg);
    case 6:
      return quadratureFree2D<QPoly, FloatType, IndexType, 6>(cell, deg);
    case 7:
      return quadratureFree2D<QPoly, FloatType, IndexType, 7>(cell, deg);
    case 8:
      return quadratureFree2D<QPoly, FloatType, IndexType, 8>(cell, deg);
    default:
      return quadratureFree2D<QPoly, FloatType, IndexType, 0>(cell, deg);
  }
}

namespace old {
using AreaIntegral = Eigen::MatrixXd;
using EdgeIntegral = Eigen::Tensor<double, 3>;

std::pair<AreaIntegral, EdgeIntegral> quadratureFree2D(
    const Cell2D<double, uint32_t> &cell, size_t deg) {
  long int m = cell.vtxs.cols();
  AreaIntegral AI(deg + 1, deg + 1);
  EdgeIntegral EI(deg + 1, deg + 1, m);

  constexpr double d = 2.0;

  // this outside the loop makes a significant difference
  std::vector<std::array<double, 2>> vxy(deg + 1);
  for (long int vi = 0; vi < m; ++vi) {
    const double x1 = cell.vtxs(0, vi);
    const double y1 = cell.vtxs(1, vi);
    const double x2 = cell.vtxs(0, (vi + 1) % m);
    const double y2 = cell.vtxs(1, (vi + 1) % m);

    const double y2y1 = y2 - y1;
    const double x1x2 = x1 - x2;
    const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
    const double bi = (y2y1 * x1 + x1x2 * y1) / dij;

    EI(0, 0, vi) = dij / (d - 1);
    AI(0, 0) = EI(0, 0, vi) / 2.0;

    vxy[0] = {{x2, y2}};
    for (size_t k = 1; k < deg + 1; ++k) {
      vxy[k] = {{vxy[k - 1][0] * x2, vxy[k - 1][1] * y2}};
      const double k1 = k - 1;
      const double den1 = k + 1;
      EI(k, 0, vi) = (dij * vxy[k - 1][0] + x1 * k1 * EI(k - 1, 0, vi)) / den1;
      EI(0, k, vi) = (dij * vxy[k - 1][1] + y1 * k1 * EI(0, k - 1, vi)) / den1;
      const double den = k + 2;
      AI(k, 0) += bi * EI(k, 0, vi) / den;
      AI(0, k) += bi * EI(0, k, vi) / den;
    }

    for (size_t i = 1; i < deg + 1; ++i) {
      for (size_t j = 1; j < deg + 1; ++j) {
        size_t ij = i + j;
        EI(i, j, vi) = (dij * vxy[i - 1][0] * vxy[j - 1][1] +
                        x1 * i * EI(i - 1, j, vi) + y1 * j * EI(i, j - 1, vi)) /
                       (1 + ij);
        AI(i, j) += bi * EI(i, j, vi) / (2 + ij);
      }
    }
  }

  return {AI, EI};
}
}  // namespace old

}  // namespace qfree
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QFREE_HPP_