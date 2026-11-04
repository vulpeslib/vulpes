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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"

#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/polynomials/ndpolynomial.hpp"
#include "vulpes/quadrature/gauss.hpp"

namespace vulpes {
namespace fe {

namespace internal {

Eigen::VectorXd gaussLobattoRoots(Eigen::Index N) {
  const auto qrule_gl = qrule::gmpGaussLobattoQuadrature(N, 128);
  Eigen::VectorXd result(N);
  for (Eigen::Index i = 0; i < N; ++i) {
    result[N - i - 1] = qrule_gl.nodes[i].point[0].get_d();
  }
  return result;
}

Eigen::VectorXd evalLegendre(const Eigen::VectorXd& x, Eigen::Index n) {
  // WARNING: static variable with non-static storage
  // TODO: evaluate if keep static, should avoid static variable with non-static
  // storage
  static std::vector<polynomial::Polynomial<mpf_class>> legendre_polys;
  if (static_cast<std::size_t>(n) >= legendre_polys.size()) {
    const auto legendre_polys_mpq =
        polynomial::buildLegendrePolynomials<mpq_class>(n + 1);
    legendre_polys.clear();
    for (const auto& poly : legendre_polys_mpq) {
      legendre_polys.push_back(poly.to<mpf_class>());
    }
  }
  Eigen::VectorXd result(x.size());
  const mpf_class normalization = ::sqrt(mpf_class(2) / mpf_class(2 * n + 1));
  for (Eigen::Index i = 0; i < result.size(); ++i) {
    result[i] =
        mpf_class(legendre_polys[n].evaluate(x[i]) / normalization).get_d();
  }
  return result;
};

Eigen::VectorXd computeWarp(Eigen::Index N, const Eigen::VectorXd& rout) {
  Eigen::VectorXd LGLr = gaussLobattoRoots(N + 1);
  Eigen::VectorXd req = Eigen::VectorXd::LinSpaced(N + 1, -1.0, 1.0);

  Eigen::MatrixXd Veq(req.size(), N + 1);
  for (Eigen::Index j = 0; j <= N; ++j) {
    Veq.col(j) = evalLegendre(req, j);
  }

  const Eigen::Index Nr = rout.size();
  Eigen::MatrixXd Pmat(N + 1, Nr);
  for (Eigen::Index i = 0; i <= N; ++i) {
    Pmat.row(i) = evalLegendre(rout, i);
  }

  Eigen::MatrixXd Lmat = Veq.transpose().partialPivLu().solve(Pmat);
  Eigen::VectorXd warp = Lmat.transpose() * (LGLr - req);
  Eigen::VectorXd zerof = (rout.array().abs() < 1.0 - 1e-10).cast<double>();
  Eigen::VectorXd sf = 1.0 - (zerof.array() * rout.array()).square();

  return warp.array() / sf.array() + warp.array() * (zerof.array() - 1.0);
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> computeWarpAndBlend(
    Eigen::Index N,
    double alpha,
    const Eigen::VectorXd& L1,
    const Eigen::VectorXd& L2,
    const Eigen::VectorXd& L3) {
  // blend
  Eigen::VectorXd b1 = 4.0 * L2.array() * L3.array();
  Eigen::VectorXd b2 = 4.0 * L1.array() * L3.array();
  Eigen::VectorXd b3 = 4.0 * L1.array() * L2.array();

  // warp
  Eigen::VectorXd w1 = computeWarp(N, L3 - L2);
  Eigen::VectorXd w2 = computeWarp(N, L1 - L3);
  Eigen::VectorXd w3 = computeWarp(N, L2 - L1);

  // warp & blend
  Eigen::VectorXd wb1 =
      b1.array() * w1.array() * (1.0 + (alpha * L1.array()).square());
  Eigen::VectorXd wb2 =
      b2.array() * w2.array() * (1.0 + (alpha * L2.array()).square());
  Eigen::VectorXd wb3 =
      b3.array() * w3.array() * (1.0 + (alpha * L3.array()).square());

  // to cartesian
  Eigen::VectorXd dx = 1.0 * wb1 + std::cos(2.0 * M_PI / 3.0) * wb2 +
                       std::cos(4.0 * M_PI / 3.0) * wb3;
  Eigen::VectorXd dy = 0.0 * wb1 + std::sin(2.0 * M_PI / 3.0) * wb2 +
                       std::sin(4.0 * M_PI / 3.0) * wb3;
  return {dx, dy};
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> nodes2D(Eigen::Index N) {
  static constexpr double alpha_opt[16] = {
      0,      0.0000, 0.0000, 1.4152, 0.1001, 0.2751, 0.9800, 1.0999,
      1.2832, 1.3648, 1.4773, 1.4959, 1.5743, 1.5770, 1.6223, 1.6258};
  const double alpha = (N < 16) ? alpha_opt[N] : 5.0 / 3.0;
  const Eigen::Index Np = (N + 1) * (N + 2) / 2;

  Eigen::VectorXd L1(Np), L3(Np), L2(Np);
  Eigen::Index idx = 0;

  for (Eigen::Index n = 0; n <= N; ++n) {
    for (Eigen::Index m = 0; m <= N - n; ++m) {
      L1(idx) = static_cast<double>(n) / static_cast<double>(N);
      L3(idx) = static_cast<double>(m) / static_cast<double>(N);
      idx++;
    }
  }

  L2 = 1.0 - L1.array() - L3.array();
  Eigen::VectorXd x = -L2 + L3;
  Eigen::VectorXd y = (-L2 - L3 + 2.0 * L1) / std::sqrt(3.0);
  const auto [dx, dy] = computeWarpAndBlend(N, alpha, L1, L2, L3);
  return {x + dx, y + dy};
}

Eigen::Matrix2Xd xy2rs(const std::pair<Eigen::VectorXd, Eigen::VectorXd>& xy) {
  const auto& [x, y] = xy;
  const Eigen::VectorXd L1 = ((std::sqrt(3.0) * y).array() + 1.0) / 3.0;
  const Eigen::VectorXd L2 =
      ((-3.0 * x).array() - (std::sqrt(3.0) * y).array() + 2.0) / 6.0;
  const Eigen::VectorXd L3 =
      ((3.0 * x).array() - (std::sqrt(3.0) * y).array() + 2.0) / 6.0;

  Eigen::Matrix2Xd result(2, L3.size());
  result.row(0) = (-L2 + L3 - L1).array() * 0.5 + 0.5;
  result.row(1) = (-L2 - L3 + L1).array() * 0.5 + 0.5;
  return result;
}

Eigen::Vector3d normalize(const Eigen::Vector3d& v) {
  return v / v.norm();
}

Eigen::MatrixXd equinNodes3D(Eigen::Index N) {
  const double Nd = static_cast<double>(N);
  // total number of nodes
  const Eigen::Index Np = (N + 1) * (N + 2) * (N + 3) / 6;
  Eigen::MatrixXd nodes(Np, 3);

  Eigen::Index sk = 0;
  for (Eigen::Index n = 1; n <= N + 1; ++n) {
    for (Eigen::Index m = 1; m <= N + 2 - n; ++m) {
      for (Eigen::Index q = 1; q <= N + 3 - n - m; ++q) {
        nodes(sk, 0) = -1.0 + static_cast<double>(q - 1) * 2.0 / Nd;
        nodes(sk, 1) = -1.0 + static_cast<double>(m - 1) * 2.0 / Nd;
        nodes(sk, 2) = -1.0 + static_cast<double>(n - 1) * 2.0 / Nd;
        ++sk;
      }
    }
  }
  return nodes;
}

Eigen::Matrix3Xd nodes3D(Eigen::Index p) {
  // Choose optimized blending parameter
  static constexpr double alpha_opt[16] = {
      0,      0,      0,       0,      0.1002, 1.1332, 1.5608, 1.3413,
      1.2577, 1.1603, 1.10153, 0.6080, 0.4523, 0.8856, 0.8717, 0.9655};
  static constexpr double tol = 1e-10;
  const double alpha = (p < 16) ? alpha_opt[p] : 1.0;

  // Create equidistributed nodes
  Eigen::MatrixXd nodes = equinNodes3D(p);
  Eigen::VectorXd L1 = (1 + nodes.col(2).array()) / 2;
  Eigen::VectorXd L2 = (1 + nodes.col(1).array()) / 2;
  Eigen::VectorXd L3 = -(1 + nodes.col(0).array() + nodes.col(1).array() +
                         nodes.col(2).array()) /
                       2;
  Eigen::VectorXd L4 = (1 + nodes.col(0).array()) / 2;

  // Set vertices of tetrahedron
  static const Eigen::Vector3d v1(-1, -1 / sqrt(3.0), -1 / sqrt(6.0));
  static const Eigen::Vector3d v2(1, -1 / sqrt(3.0), -1 / sqrt(6.0));
  static const Eigen::Vector3d v3(0, 2 / sqrt(3.0), -1 / sqrt(6.0));
  static const Eigen::Vector3d v4(0, 0, 3 / sqrt(6.0));

  // Orthogonal axis tangents on faces 1-4
  static const Eigen::Vector3d t1[4] = {
      normalize(v2 - v1), normalize(v2 - v1), normalize(v3 - v2),
      normalize(v3 - v1)};
  static const Eigen::Vector3d t2[4] = {
      normalize(v3 - 0.5 * (v1 + v2)), normalize(v4 - 0.5 * (v1 + v2)),
      normalize(v4 - 0.5 * (v2 + v3)), normalize(v4 - 0.5 * (v1 + v3))};

  // Warp and blend for each face
  Eigen::Matrix<double, -1, 3> XYZ = L3 * v1.transpose() + L4 * v2.transpose() +
                                     L2 * v3.transpose() + L1 * v4.transpose();
  Eigen::Matrix<double, -1, 3> shift = decltype(shift)::Zero(nodes.rows(), 3);

  static constexpr Eigen::Index permutations[4][4] = {
      {0, 1, 2, 3}, {1, 0, 2, 3}, {2, 0, 3, 1}, {3, 0, 2, 1}};
  const Eigen::VectorXd* Ls[] = {&L1, &L2, &L3, &L4};
  for (Eigen::Index face = 0; face < 4; ++face) {
    const Eigen::VectorXd& La = *Ls[permutations[face][0]];
    const Eigen::VectorXd& Lb = *Ls[permutations[face][1]];
    const Eigen::VectorXd& Lc = *Ls[permutations[face][2]];
    const Eigen::VectorXd& Ld = *Ls[permutations[face][3]];

    const auto [warp1, warp2] = computeWarpAndBlend(p, alpha, Lb, Lc, Ld);

    Eigen::VectorXd blend = Lb.array() * Lc.array() * Ld.array();

    Eigen::VectorXd denom = (Lb.array() + 0.5 * La.array()) *
                            (Lc.array() + 0.5 * La.array()) *
                            (Ld.array() + 0.5 * La.array());

    for (Eigen::Index i = 0; i < denom.size(); ++i) {
      if (denom(i) > tol) {
        blend(i) =
            (1 + (alpha * La(i)) * (alpha * La(i))) * blend(i) / denom(i);
      }
    }

    shift += (blend.array() * warp1.array()).matrix() * t1[face].transpose() +
             (blend.array() * warp2.array()).matrix() * t2[face].transpose();

    for (Eigen::Index i = 0; i < La.size(); ++i) {
      if ((La(i) < tol) && ((Lb(i) < tol) || (Lc(i) < tol) || (Ld(i) < tol))) {
        shift.row(i) = warp1(i) * t1[face] + warp2(i) * t2[face];
      }
    }
  }

  XYZ += shift;

  return XYZ.transpose();
}

Eigen::Matrix3Xd xyz2rst(const Eigen::Matrix3Xd& xyz) {
  // Code to compute the static transformation matrix
  // *************************************************************************
  // Define the vertices of the equilateral tetrahedron
  // Eigen::Vector<mpf_class, 3> v1(-1, -1 / ::sqrt(mpf_class(3)),
  //                                -1 / ::sqrt(mpf_class(6)));
  // Eigen::Vector<mpf_class, 3> v2(1, -1 / ::sqrt(mpf_class(3)),
  //                                -1 / ::sqrt(mpf_class(6)));
  // Eigen::Vector<mpf_class, 3> v3(0, 2 / ::sqrt(mpf_class(3)),
  //                                -1 / ::sqrt(mpf_class(6)));
  // Eigen::Vector<mpf_class, 3> v4(0, 0, 3 / ::sqrt(mpf_class(6)));
  // Calculate the rst to xyz transformation matrix A
  // Eigen::Matrix<mpf_class, 3, 3> transform;
  // transform.col(0) = 0.5 * (v2 - v1);
  // transform.col(1) = 0.5 * (v3 - v1);
  // transform.col(2) = 0.5 * (v4 - v1);
  // Eigen::Matrix<mpf_class, 3, 3> inv_transform = transform.inverse();
  // *************************************************************************
  static const Eigen::Vector3d v1(-1., -1 / std::sqrt(3), -1 / std::sqrt(6));
  static const Eigen::Vector3d v2(1, -1 / std::sqrt(3), -1 / std::sqrt(6));
  static const Eigen::Vector3d v3(0, 2 / std::sqrt(3), -1 / std::sqrt(6));
  static const Eigen::Vector3d v4(0, 0, 3 / std::sqrt(6));
  static const Eigen::Vector3d v0 = 0.5 * (v2 + v3 + v4 - v1).array();
  static const Eigen::Matrix3d s_inv_transform =
      (Eigen::Matrix3d() << 1.00000000000000000e+00, -5.77350269189625765e-01,
       -4.08248290463863016e-01, 0.00000000000000000e+00,
       1.15470053837925153e+00, -4.08248290463863016e-01,
       0.00000000000000000e+00, 0.00000000000000000e+00,
       1.22474487139158905e+00)
          .finished();
  return (s_inv_transform * (xyz.colwise() - v0)).array() * 0.5 + 0.5;
}

}  // namespace internal
}  // namespace fe
}  // namespace vulpes
