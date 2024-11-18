// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#ifndef VULPES_QUADRATURE_QLIBRARY_HPP_
#define VULPES_QUADRATURE_QLIBRARY_HPP_

#include <cstddef>
#include <memory>
#include <utility>

#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"

namespace vulpes {
namespace qrule {

enum QuadtratureElemType { Simplex, TensorLegendre, TensorLobatto };

template <std::size_t Dim>
class QuadratureLibrary {
 public:
  using float_t = double;
  using QRule = QuadratureRule<float_t, Dim>;
  using QRuleRef = std::shared_ptr<QRule>;
  using QuadratureKey = std::pair<QuadtratureElemType, std::size_t>;

  static QRuleRef getRule(QuadtratureElemType elem_type, std::size_t order) {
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
            QuadratureLibrary<Dim>::makeRule(elem_type, order);
        s_quadrature_library[key] = rule;
        return rule;
      }
    } else {
      static_assert(Dim * 0,
                    "Not implemented quadrature rules for Dim > 3 or Dim == 0");
    }
  };

 protected:
  static constexpr int s_gmp_precision = 256;
  static QRuleRef makeRule(QuadtratureElemType elem_type, std::size_t order) {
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
        assert(Dim > 1);
        if constexpr (Dim == 1) {
          return nullptr;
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
    for (auto &pt : qrule_mpf.nodes) {
      pt.weight /= float_t(1 << Dim);
      for (std::size_t d = 0; d < Dim; ++d) {
        pt.point[d] = pt.point[d] * 0.5 + 1.0;
      }
    }
    return std::make_shared<QRule>(castRule<float_t>(qrule_mpf));
  }
};

}  // namespace qrule
}  // namespace vulpes
#endif  // VULPES_QUADRATURE_QLIBRARY_HPP_
