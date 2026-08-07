// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GdimU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT AdimY WARRAdimTY; without even the implied warranty of
// MERCHAdimTABILITY or FITdimESS FOR A PARTICULAR PURPOSE. See the GdimU
// General Public License for more details.
//
// You should have received a copy of the GdimU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_QUADRATURE_QLIBRARY_HPP_
#define VULPES_QUADRATURE_QLIBRARY_HPP_

#include <cassert>
#include <cstddef>
#include <map>
#include <memory>
#include <utility>

#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"

namespace vulpes {
namespace qrule {

/// @brief Enum representing the type of quadrature element.
enum QuadratureElemType : uint8_t {
  Simplex,         ///< Quadrature over a simplex (e.g., triangles, tetrahedra).
  TensorLegendre,  ///< Tensor-product Gauss-Legendre quadrature.
  TensorLobatto    ///< Tensor-product Gauss-Lobatto quadrature.
};

/**
 * @class QuadratureLibrary
 * @brief A library for managing and generating quadrature rules for numerical
 * integration.
 *
 * The `QuadratureLibrary` class provides a mechanism to lazily generate and
 * cache quadrature rules for various element types and integration orders. The
 * rules are generated for a specific spatial dimension and can be accessed
 * using a key consisting of the element type and order.
 *
 * The coefficient of the polynomials are computed **exactly** by using
 * `mpq_class` (a class that represent a fraction in arbitrary precision
 * implemented in [GNU GMP](https://gmplib.org/)) using the recursive formula of
 * [Legendre polynomials](https://en.wikipedia.org/wiki/Legendre_polynomials)
 * (Bonnet's recursion formula).
 * Evaluation of the polynomials is done using the `mpf_class` to handle
 * floating point in arbitrary precision. Nodes and points are computed using
 * Newton's iterations
 *
 * For the n-dimensional simplex we employ the following strategy:
 * - Tabulated literature quadrature rules for low order. We choose rules that
 * have positive weights and internal points. Different sources consider
 * different reference triangles, thus a tranformation may be needed. Original
 * points are in the repo as raw files. At the following links you may find a
 * review of the quadrature rules
 * http://web.archive.org/web/20240415021756/https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html,
 * https://github.com/MatteoCaldana/legacy-quadpy
 * - General rules for high-order.
 * The tradeoff is that literature quadrature have less quadrature points, thus
 * are cheaper, but (by nature) less general.
 *
 * @tparam Dim The spatial dimension of the quadrature rules (1, 2, or 3).
 */
template <std::size_t Dim, typename FloatType>
class QuadratureLibrary {
 public:
  /// @brief Floating-point type used for quadrature computations.
  using float_t = FloatType;
  /// @brief Type alias for a quadrature rule in the given dimension.
  using QRule = QuadratureRule<float_t, Dim>;
  /// @brief Type alias for a shared pointer to a quadrature rule.
  using QRuleRef = std::shared_ptr<QRule>;
  /// @brief Key type for identifying quadrature rules, based on element type
  /// and order.
  using QuadratureKey = std::pair<QuadratureElemType, std::size_t>;

  /**
   * @brief Retrieves a quadrature rule for a given element type and order.
   *
   * If the requested rule does not exist in the library, it will be generated
   * and cached.
   *
   * @param elem_type The type of quadrature element (e.g., `Simplex`,
   * `TensorLegendre`, `TensorLobatto`).
   * @param order The integration order of the quadrature rule.
   * @return A shared pointer to the quadrature rule.
   */
  static QRuleRef getRule(QuadratureElemType elem_type, std::size_t order);

 protected:
  /// @brief GMP precision used for high-accuracy floating-point computations.
  static constexpr int s_gmp_precision = 256;
  /**
   * @brief Generates a quadrature rule for the specified element type and
   * order.
   *
   * This method performs the actual computation of the quadrature rule, which
   * includes scaling and potentially converting between representations.
   *
   * @param elem_type The type of quadrature element.
   * @param order The integration order of the quadrature rule.
   * @return A shared pointer to the generated quadrature rule.
   */
  static QRuleRef makeRule(QuadratureElemType elem_type, std::size_t order);
};

template <std::size_t Dim, typename FloatType>
QuadratureLibrary<Dim, FloatType>::QRuleRef
QuadratureLibrary<Dim, FloatType>::getRule(
    QuadratureElemType elem_type, std::size_t order) {
  // rule storage
  static std::map<QuadratureKey, QRuleRef> s_quadrature_library;
  // lazy build of the rules
  if constexpr (Dim >= 1 && Dim <= 3) {
    const auto key = QuadratureKey{elem_type, order};
    const auto it = s_quadrature_library.find(key);
    if (it != s_quadrature_library.cend()) {
      return it->second;
    } else {
      const QRuleRef rule =
          QuadratureLibrary<Dim, FloatType>::makeRule(elem_type, order);
      s_quadrature_library[key] = rule;
      return rule;
    }
  } else {
    static_assert(
        Dim * 0, "Not implemented quadrature rules for Dim > 3 or Dim == 0");
  }
};

template <std::size_t Dim, typename FloatType>
QuadratureLibrary<Dim, FloatType>::QRuleRef
QuadratureLibrary<Dim, FloatType>::makeRule(
    QuadratureElemType elem_type, std::size_t order) {
  QuadratureRule<mpf_class, Dim> qrule_mpf;
  switch (elem_type) {
    case TensorLegendre: {
      QuadratureRule<mpf_class, 1> qrule_mpf_1d =
          gmpGaussLegendreQuadrature(order, s_gmp_precision);
      qrule_mpf = buildTensorQuadrature<Dim>(qrule_mpf_1d);
      break;
    }
    case TensorLobatto: {
      QuadratureRule<mpf_class, 1> qrule_mpf_1d =
          gmpGaussLobattoQuadrature(order, s_gmp_precision);
      qrule_mpf = buildTensorQuadrature<Dim>(qrule_mpf_1d);
      break;
    }
    case Simplex: {
      assert(Dim > 0);
      if constexpr (Dim == 1) {
        // `order` means polynomial degree here, matching the Dim==2/3
        // branches below (getTriangleTabledQuadrature/
        // getTetrahedronTabledQuadrature both take a degree) and every
        // caller, which sizes `order` from FE expression degrees
        // (WeakFormIntegratorSimplexify::computeMaxOrder()) uniformly for
        // both the cell rule and the (Dim-1) face rule.
        // gmpGaussLegendreQuadrature itself takes a point count n, exact to
        // degree 2n-1 (see its docstring in gauss.hpp) -- convert degree to the
        // minimal exact n.
        const std::size_t n_pts = order / 2 + 1;
        qrule_mpf = gmpGaussLegendreQuadrature(n_pts, s_gmp_precision);
      } else {
        bool tabled = false;
        if constexpr (Dim == 2) {
          if (order <= num_triangle_tabled_rules) {
            qrule_mpf = getTriangleTabledQuadrature(order);
            tabled = true;
          }
        }
        if constexpr (Dim == 3) {
          if (order <= num_tetrahedron_tabled_rules) {
            qrule_mpf = getTetrahedronTabledQuadrature(order);
            tabled = true;
          }
        }
        if (!tabled) {
          const QuadratureRule<mpf_class, Dim + 1> qrule_bary_mpf =
              mpfGrundammMoellerQuadrature<Dim>(order, s_gmp_precision);
          qrule_mpf = baricentrycToCartesian(qrule_bary_mpf);
        }
      }
      break;
    }
    default: {
      assert(false);
      return nullptr;
    }
  }
  // rescale in [0, 1]
  for (auto& pt : qrule_mpf.nodes) {
    pt.weight /= (1 << Dim);
    for (std::size_t d = 0; d < Dim; ++d) {
      pt.point[d] = pt.point[d] * 0.5 + 0.5;
    }
  }
  return std::make_shared<QRule>(castRule<float_t>(qrule_mpf));
}

}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QLIBRARY_HPP_
