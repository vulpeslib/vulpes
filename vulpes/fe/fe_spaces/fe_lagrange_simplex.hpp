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

#ifndef VULPES_FE_FE_SPACES_FE_LAGRANGE_SIMPLEX_HPP_
#define VULPES_FE_FE_SPACES_FE_LAGRANGE_SIMPLEX_HPP_

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mapping.hpp"
#include "vulpes/polynomials/ndpolynomial.hpp"
#include "vulpes/quadrature/gauss.hpp"

namespace vulpes {
namespace fe {

namespace internal {

/**
 * @brief Compute the equi-spaced nodes on a simplex in Dim dimensions
 */
template <std::size_t Dim>
struct LagrangianNodesPolicy {
  using real_t = mpq_class;
  static std::vector<Point<real_t, Dim>> computeNodes(std::size_t n_pts) {
    const auto n_pts1 = real_t(n_pts - 1);
    std::vector<Point<real_t, Dim>> linspace;
    for (std::size_t j = 0; j < vmath::pow(n_pts, Dim); ++j) {
      Point<real_t, Dim> pt;
      std::size_t idx = j;
      std::size_t idx_sum = 0;
      for (std::size_t d = 0; d < Dim; ++d) {
        const auto idx_d = idx % n_pts;
        idx_sum += idx_d;
        pt[d] = real_t(idx_d) / n_pts1;
        idx /= n_pts;
      }
      if (idx_sum > (n_pts - 1)) {
        continue;
      }
      linspace.push_back(pt);
    }
    return linspace;
  }
};

// following code is heavily inspired from https://github.com/tcew/nodal-dg
Eigen::VectorXd gaussLobattoRoots(Eigen::Index N);
Eigen::VectorXd evalLegendre(const Eigen::VectorXd& x, Eigen::Index n);
Eigen::VectorXd computeWarp(Eigen::Index N, const Eigen::VectorXd& rout);
std::pair<Eigen::VectorXd, Eigen::VectorXd> computeWarpAndBlend(
    Eigen::Index N,
    double alpha,
    const Eigen::VectorXd& L1,
    const Eigen::VectorXd& L2,
    const Eigen::VectorXd& L3);
std::pair<Eigen::VectorXd, Eigen::VectorXd> nodes2D(Eigen::Index N);
Eigen::Matrix2Xd xy2rs(const std::pair<Eigen::VectorXd, Eigen::VectorXd>& xy);
Eigen::Vector3d normalize(const Eigen::Vector3d& v);
Eigen::MatrixXd equinNodes3D(Eigen::Index N);
Eigen::Matrix3Xd nodes3D(Eigen::Index p);
Eigen::Matrix3Xd xyz2rst(const Eigen::Matrix3Xd& xyz);

/**
 * @brief Compute the warp&blend nodes on a simplex in Dim dimensions
 * See: Warburton, Tim. "An explicit construction of interpolation nodes on
 * the simplex." Journal of engineering mathematics 56 (2006): 247-262.
 *
 * The nodes enjoy better interpolation properties than the equi-spaced ones,
 * in particular a much smaller Lebesque constant.
 */
template <std::size_t Dim>
struct WarpAndBlendNodesPolicy {
  using real_t = mpf_class;
  static std::vector<Point<real_t, Dim>> computeNodes(std::size_t n_pts) {
    constexpr double k_tol = 2 * std::numeric_limits<double>::epsilon();
    // we are upcasting the precision because we are taking this approximate
    // nodes as exact. Indeed, the nodes univocally define the Lagrangian basis,
    // thus, we take them as our ground truth even if (potentially) a better
    // basis with smaller Lebesque constant could be found (by optimizing alpha)
    std::vector<Point<real_t, Dim>> nodes;
    const Eigen::Index order = static_cast<Eigen::Index>(n_pts - 1);
    if constexpr (Dim == 1) {
      const auto qrule_gl = qrule::gmpGaussLobattoQuadrature(n_pts, 256);
      for (std::size_t i = 0; i < n_pts; ++i) {
        nodes.emplace_back(qrule_gl.nodes[n_pts - i - 1].point[0]);
      }
    } else if constexpr (Dim == 2) {
      const auto nodes_d = xy2rs(nodes2D(order));
      for (Eigen::Index i = 0; i < nodes_d.cols(); ++i) {
        real_t x = nodes_d(0, i);
        real_t y = nodes_d(1, i);
        // clip to border
        if (x < k_tol) {
          x = 0.0;
        }
        if (y < k_tol) {
          y = 0.0;
        }
        if (x + y > 1.0 - k_tol) {
          x /= (x + y);
          y /= (x + y);
        }
        nodes.push_back(Point<real_t, Dim>{x, y});
      }
    } else if constexpr (Dim == 3) {
      const auto nodes_d = xyz2rst(nodes3D(order));
      for (Eigen::Index i = 0; i < nodes_d.cols(); ++i) {
        // clip to border
        const Point<real_t, Dim> node = nodes_d.col(i).template cast<real_t>();
        Point<real_t, Dim> clipped_node = node.unaryExpr(
            [](const real_t& v) { return v < k_tol ? real_t(0.0) : v; });
        if (clipped_node.sum() > 1.0 - k_tol) {
          clipped_node = clipped_node.array() / clipped_node.sum();
        }
        nodes.push_back(clipped_node);
      }
    } else {
      static_assert(
          Dim * 0 && "WarpAndBlendNodesPolicy not implemented for this Dim.");
    }
    return nodes;
  }
};
}  // namespace internal

/**
 * @brief General finite element space on a simplex with (nodal) Lagrangian
 * basis function, can be either continuous or discontinuous.
 *
 * The basis function can be either the classic Lagrangian interpolan on
 * equi-spaced nodes or the spectral warp-and-blend basis by Warburton and
 * Hestaven that is proven to have a much better conditioning.
 *
 * The continuous/discontinuous variant are enforced by the `DofPolicy`
 */
template <std::size_t Dim, typename DofPolicy, typename NodePolicy>
class FeSpaceLagrangeP : public FeSpaceBase<
                             Dim,
                             internal::real_t,
                             DofPolicy,
                             FeSpaceLagrangeP<Dim, DofPolicy, NodePolicy>> {
 public:
  using Polynomial = polynomial::NdPolynomial<internal::real_t, Dim>;
  explicit FeSpaceLagrangeP(std::size_t order)
      : FeSpaceBase<
            Dim,
            internal::real_t,
            DofPolicy,
            FeSpaceLagrangeP<Dim, DofPolicy, NodePolicy>>(order) {
    const auto nodes = NodePolicy::computeNodes(order + 1);
    const auto coef = internal::computeLagrangianPolyCoef<Dim>(nodes);
    m_polys.reserve(coef.cols());
    for (int64_t basis_id = 0; basis_id < coef.cols(); ++basis_id) {
      // create a new polynomial with rows coefficients
      m_polys.emplace_back(coef.rows());
      for (int64_t mono_id = 0; mono_id < coef.rows(); ++mono_id) {
        // get the exponents of the current monomial
        const std::array<std::size_t, Dim> exps =
            monomial::getMonomial<Dim, std::size_t>(mono_id);
        // set the coefficient of the polynomial (dimension independent)
        std::apply(
            [&](auto... args) {
              m_polys.back().coef(args...) =
                  vmath::to<internal::real_t>(coef(mono_id, basis_id));
            },
            exps);
      }
    }

    // save nodes
    for (const auto& pt : nodes) {
      m_nodes.push_back(pt.template cast<internal::real_t>());
    }
  }

  const auto& getNodes() const { return m_nodes; }
  const auto& getBasis() const { return m_polys; }
  inline static constexpr FeType elemType() { return FeType::Simplex; };

  template <typename CellType>
  inline static constexpr auto getMapping(const CellType& cell) {
    // TODO: compute simplex mapping
    return 0;
  };

 protected:
  std::vector<Polynomial> m_polys;
  std::vector<Point<internal::real_t, Dim>> m_nodes;
};

/**
 * @brief Continuous lagrangian finite element space with equi-spaced nodes
 */
template <std::size_t Dim>
using FeSpaceLagrangeCP = FeSpaceLagrangeP<
    Dim,
    DofPolicyFeSpaceCP<Dim>,
    internal::LagrangianNodesPolicy<Dim>>;

/**
 * @brief Discontinuous lagrangian finite element space with equi-spaced nodes
 */
template <std::size_t Dim>
using FeSpaceLagrangeDP = FeSpaceLagrangeP<
    Dim,
    DofPolicyFeSpaceDP<Dim>,
    internal::LagrangianNodesPolicy<Dim>>;

/**
 * @brief Continuous spectral finite element space with optimal conditioning
 */
template <std::size_t Dim>
using FeSpaceSpectralCP = FeSpaceLagrangeP<
    Dim,
    DofPolicyFeSpaceCP<Dim>,
    internal::WarpAndBlendNodesPolicy<Dim>>;

/**
 * @brief Discontinuous spectral finite element space with optimal conditioning
 */
template <std::size_t Dim>
using FeSpaceSpectralDP = FeSpaceLagrangeP<
    Dim,
    DofPolicyFeSpaceDP<Dim>,
    internal::WarpAndBlendNodesPolicy<Dim>>;

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_SPACES_FE_LAGRANGE_SIMPLEX_HPP_
