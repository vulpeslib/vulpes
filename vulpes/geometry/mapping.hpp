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

#ifndef VULPES_GEOMETRY_MAPPING_HPP_
#define VULPES_GEOMETRY_MAPPING_HPP_

#include "vulpes/geometry/traits.hpp"

namespace vulpes {
namespace geometry {

template <typename FloatType, std::size_t Dim, typename Mapping>
class MappingBase {
 public:
  constexpr Point<FloatType, Dim> transform(
      const Point<FloatType, Dim> &pt) const {
    return self().transform(pt);
  }
  constexpr void transform_(Eigen::Map<Point<FloatType, Dim>> pt) const {
    self().transform(pt);
  }
  constexpr Eigen::Matrix<FloatType, Dim, Dim> jacobian(
      const Point<FloatType, Dim> &pt) const {
    return self().jacobian(pt);
  }
  constexpr FloatType jacobianDet(const Point<FloatType, Dim> &pt) const {
    return self().jacobianDet(pt);
  }

 protected:
  auto &self() { return static_cast<Mapping const &>(*this); }
  const auto &self() const { return static_cast<Mapping &>(*this); }
};

template <typename FloatType, std::size_t Dim>
class CartesianMapping
    : MappingBase<FloatType, Dim, CartesianMapping<FloatType, Dim>> {
 public:
  constexpr CartesianMapping(const Point<FloatType, Dim> &stretches,
                             const Point<FloatType, Dim> &translations)
      : m_jacobian_diag(stretches),
        m_translations(translations),
        m_jacobian_det(m_jacobian_diag.prod()),
        m_jacobian_inv_diag(m_jacobian_diag.array().inverse()),
        m_translations_inv(-m_jacobian_inv_diag.array() *
                           m_translations.array()) {}

  CartesianMapping(const Eigen::Matrix<double, Dim, 2> &bbox)
      : CartesianMapping((bbox.col(1) - bbox.col(0)) * 0.5,
                         (bbox.col(1) + bbox.col(0)) * 0.5) {}

  constexpr void transform_(Eigen::Map<Point<FloatType, Dim>> pt) const {
    pt.array() *= m_jacobian_diag.array();
    pt += m_translations;
  }
  constexpr void transformInv_(Eigen::Map<Point<FloatType, Dim>> pt) const {
    pt.array() *= m_jacobian_inv_diag.array();
    pt += m_translations_inv;
  }
  constexpr Point<FloatType, Dim> transform(
      const Point<FloatType, Dim> &pt) const {
    return (pt.array() * m_jacobian_diag.array()).matrix() + m_translations;
  }
  constexpr Point<FloatType, Dim> transformInv(
      const Point<FloatType, Dim> &pt) const {
    return pt.array() * m_jacobian_inv_diag.array() + m_translations_inv;
  }
  constexpr FloatType jacobianDet(const Point<FloatType, Dim> &) const {
    return m_jacobian_det;
  }
  constexpr Point<FloatType, Dim> jacobianInv(
      const Point<FloatType, Dim> &) const {
    return m_jacobian_inv_diag;
  }

  void setJacobianDet(FloatType det) { m_jacobian_det = det; }

  const auto &getJacobian() const { return m_jacobian_diag; }
  const auto &getTranslation() const { return m_translations; }
  const auto &getJacobianInv() const { return m_jacobian_inv_diag; }
  const auto &getTranslationInv() const { return m_translations_inv; }

 protected:
  const Point<FloatType, Dim> m_jacobian_diag;
  const Point<FloatType, Dim> m_translations;
  FloatType m_jacobian_det;
  const Point<FloatType, Dim> m_jacobian_inv_diag;
  const Point<FloatType, Dim> m_translations_inv;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_MAPPING_HPP_
