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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_GEOMETRY_MAPPING_HPP_
#define VULPES_GEOMETRY_MAPPING_HPP_

#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, std::size_t Dim, typename Mapping>
class MappingBase {
 public:
  using MappingType = Mapping;

  // constexpr Point<FloatType, Dim> transform(
  //     const Point<FloatType, Dim>& pt) const {
  //   return self().transform(pt);
  // }

  // constexpr void transform_(Eigen::Map<Point<FloatType, Dim>> pt) const {
  //   self().transform(pt);
  // }
  // constexpr Eigen::Matrix<FloatType, Dim, Dim> jacobian(
  //     const Point<FloatType, Dim>& pt) const {
  //   return self().jacobian(pt);
  // }
  // constexpr FloatType jacobianDet(const Point<FloatType, Dim>& pt) const {
  //   return self().jacobianDet(pt);
  // }

 protected:
  auto& self() { return static_cast<Mapping const&>(*this); }
  const auto& self() const { return static_cast<Mapping&>(*this); }
};

template <typename FloatType, std::size_t Dim>
class CartesianMapping
    : MappingBase<FloatType, Dim, CartesianMapping<FloatType, Dim>> {
 public:
  constexpr CartesianMapping(
      const Point<FloatType, Dim>& stretches,
      const Point<FloatType, Dim>& translations)
      : m_jacobian_diag(stretches),
        m_translations(translations),
        m_jacobian_det(m_jacobian_diag.prod()),
        m_jacobian_inv_diag(m_jacobian_diag.array().inverse()),
        m_translations_inv(
            -m_jacobian_inv_diag.array() * m_translations.array()) {}

  explicit CartesianMapping(const Eigen::Matrix<double, Dim, 2>& bbox)
      : CartesianMapping(
            (bbox.col(1) - bbox.col(0)) * 0.5,
            (bbox.col(1) + bbox.col(0)) * 0.5) {}

  template <typename Derived>
  constexpr void transform_(Eigen::MatrixBase<Derived>& pts) const {
    assert(pts.rows() == Dim);
    for (Eigen::Index i = 0; i < pts.cols(); ++i) {
      for (std::size_t d = 0; d < Dim; ++d) {
        pts(d, i) *= m_jacobian_diag[d];
        pts(d, i) += m_translations[d];
      }
    }
  }
  template <typename Derived>
  constexpr void transformInv_(Eigen::MatrixBase<Derived>& pts) const {
    assert(pts.rows() == Dim);
    for (Eigen::Index i = 0; i < pts.cols(); ++i) {
      for (std::size_t d = 0; d < Dim; ++d) {
        pts(d, i) *= m_jacobian_inv_diag[d];
        pts(d, i) += m_translations_inv[d];
      }
    }
  }
  constexpr Point<FloatType, Dim> transform(
      const Point<FloatType, Dim>& pt) const {
    return (pt.array() * m_jacobian_diag.array()).matrix() + m_translations;
  }
  constexpr Point<FloatType, Dim> transformInv(
      const Point<FloatType, Dim>& pt) const {
    return pt.array() * m_jacobian_inv_diag.array() + m_translations_inv;
  }

  constexpr void transform(
      const Eigen::Matrix<FloatType, Dim, -1>& pts_in,
      Eigen::Matrix<FloatType, Dim, -1>& pts_out) const {
    for (Eigen::Index i = 0; i < pts_in.cols(); ++i) {
      for (std::size_t d = 0; d < Dim; ++d) {
        pts_out.coeffRef(d, i) =
            m_jacobian_diag[d] * pts_in(d, i) + m_translations[d];
      }
    }
  }
  constexpr void transformInv(
      const Eigen::Matrix<FloatType, Dim, -1>& pts_in,
      Eigen::Matrix<FloatType, Dim, -1>& pts_out) const {
    for (Eigen::Index i = 0; i < pts_in.cols(); ++i) {
      for (std::size_t d = 0; d < Dim; ++d) {
        pts_out.coeffRef(d, i) =
            m_jacobian_inv_diag[d] * pts_in(d, i) + m_translations_inv[d];
      }
    }
  }

  constexpr FloatType jacobianDet(const Point<FloatType, Dim>&) const {
    return m_jacobian_det;
  }
  constexpr Point<FloatType, Dim> jacobianInv(
      const Point<FloatType, Dim>&) const {
    return m_jacobian_inv_diag;
  }

  void setJacobianDet(FloatType det) { m_jacobian_det = det; }

  const auto& getJacobian() const { return m_jacobian_diag; }
  const auto& getTranslation() const { return m_translations; }
  const auto& getJacobianInv() const { return m_jacobian_inv_diag; }
  const auto& getTranslationInv() const { return m_translations_inv; }

 protected:
  const Point<FloatType, Dim> m_jacobian_diag;
  const Point<FloatType, Dim> m_translations;
  FloatType m_jacobian_det;
  const Point<FloatType, Dim> m_jacobian_inv_diag;
  const Point<FloatType, Dim> m_translations_inv;
};

template <typename FloatType, std::size_t Dim>
class SimplexMapping
    : MappingBase<FloatType, Dim, SimplexMapping<FloatType, Dim>> {
 public:
  explicit constexpr SimplexMapping(
      const Eigen::Matrix<FloatType, Dim, Dim + 1>& vtxs)
      : m_translations(vtxs.col(0)),
        m_homogeneous(vtxs.rightCols(Dim).colwise() - m_translations) {
    Eigen::FullPivLU<Eigen::Matrix<FloatType, Dim, Dim>> lu_decomp(
        m_homogeneous);
    m_homogeneous_inv = lu_decomp.inverse();
    m_jacobian_det = lu_decomp.determinant();
  }

  explicit constexpr SimplexMapping(
      const Eigen::Matrix<FloatType, Dim, -1>& vtxs)
      : m_translations(vtxs.col(0)),
        m_homogeneous(vtxs.rightCols(Dim).colwise() - m_translations) {
    assert(vtxs.cols() == Dim + 1);
    Eigen::FullPivLU<Eigen::Matrix<FloatType, Dim, Dim>> lu_decomp(
        m_homogeneous);
    m_homogeneous_inv = lu_decomp.inverse();
    m_jacobian_det = lu_decomp.determinant();
  }

  template <typename Derived>
  explicit constexpr SimplexMapping(
      const Eigen::MatrixBase<Derived>& vtxs,
      const Eigen::Vector<int32_t, Dim + 1>& idxs,
      bool compute_inverse = true)
      : m_translations(vtxs.col(idxs(0))) {
    for (std::size_t d = 0; d < Dim; ++d) {
      m_homogeneous.col(d) = vtxs.col(idxs(d + 1)) - m_translations;
    }
    assert(vtxs.cols() == Dim + 1);
    if (compute_inverse) {
      Eigen::FullPivLU<Eigen::Matrix<FloatType, Dim, Dim>> lu_decomp(
          m_homogeneous);
      m_homogeneous_inv = lu_decomp.inverse();
      m_jacobian_det = lu_decomp.determinant();
    }
  }

  constexpr Point<FloatType, Dim> transform(
      const Point<FloatType, Dim>& pt) const {
    return m_homogeneous * pt + m_translations;
  }
  constexpr Point<FloatType, Dim> transformInv(
      const Point<FloatType, Dim>& pt) const {
    return m_homogeneous_inv * (pt - m_translations);
  }
  constexpr FloatType jacobianDet(const Point<FloatType, Dim>&) const {
    return m_jacobian_det;
  }

 protected:
  const Point<FloatType, Dim> m_translations;
  Eigen::Matrix<FloatType, Dim, Dim> m_homogeneous;
  Eigen::Matrix<FloatType, Dim, Dim> m_homogeneous_inv;
  FloatType m_jacobian_det;
};

/**
 * @brief Compute periodic shift between two cells based on bboxes
 *
 * @tparam Dim Spatial dimension
 * @param curr_bbox Bounding box of current cell (dim x 2: [min, max])
 * @param neigh_bbox Bounding box of neighbor cell (dim x 2: [min, max])
 * @param period Period in each dimension (0.0 = not periodic)
 * @return Shift vector in PHYSICAL coordinates (+/- period per wrapped
 * dimension)
 *
 * Detects if neighbor cell is a periodic wrap by checking if center distance >
 * period/2. Returns +/- period (in physical coordinates) for each wrapped
 * dimension. The caller should apply jacobian_neigh_inv transformation to
 * convert to neighbor ref space.
 */
template <std::size_t Dim>
inline Eigen::Array<double, Dim, 1> computePeriodicShift(
    const Eigen::Matrix<double, Dim, 2>& curr_bbox,
    const Eigen::Matrix<double, Dim, 2>& neigh_bbox,
    const Eigen::Array<double, Dim, 1>& period) {
  Eigen::Array<double, Dim, 1> shift = Eigen::Array<double, Dim, 1>::Zero();

  for (std::size_t d = 0; d < Dim; ++d) {
    if (period[d] > 0.0) {  // Dimension is periodic
      // Compute bbox centers
      const double curr_center = (curr_bbox(d, 0) + curr_bbox(d, 1)) * 0.5;
      const double neigh_center = (neigh_bbox(d, 0) + neigh_bbox(d, 1)) * 0.5;

      const double distance = std::abs(neigh_center - curr_center);
      const double threshold = period[d] * 0.5;

      if (distance > threshold) {
        // Cells are wrapped in this dimension
        // Return shift in physical coordinates
        if (neigh_center > curr_center) {
          shift[d] = +period[d];  // Neighbor appears right but wraps from left
        } else {
          shift[d] = -period[d];  // Neighbor appears left but wraps from right
        }
      }
    }
  }

  return shift;
}

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MAPPING_HPP_
