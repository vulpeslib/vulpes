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

#include <gmpxx.h>
#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/polynomials/polynomial1d.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {

namespace fe {

using Point = double;

template <typename real_t>
real_t conditionNumber(const Eigen::Matrix<real_t, -1, -1>& A) {
  // Perform Singular Value Decomposition (SVD)
  Eigen::JacobiSVD<Eigen::Matrix<real_t, -1, -1>> svd(A);

  // Get the singular values
  const auto& singularValues = svd.singularValues();

  // Condition number is the ratio of the largest to the smallest singular value
  real_t condNum =
      singularValues(0) / singularValues(singularValues.size() - 1);
  return condNum;
}

// Function to compute the coefficients of Lagrangian interpolating polynomials
template <typename real_t, std::size_t Dim>
Eigen::Matrix<real_t, -1, -1> computeLagrangianPolynomials(
    const std::vector<Eigen::Vector<real_t, Dim>>& points) {
  const auto n = points.size();

  // Construct the Vandermonde matrix
  Eigen::Matrix<real_t, -1, -1> V = decltype(V)::Ones(n, n);
  for (std::size_t p = 0; p < n; ++p) {
    const auto& point = points[p];
    for (std::size_t l = 1; l < n; ++l) {
      const auto i = vulpes::monomial::getMonomial<Dim, std::size_t>(l);
      for (std::size_t d = 0; d < Dim; ++d) {
        V(p, l) *= vmath::pow(point[d], i[d]);
      }
    }
  }

  if constexpr (std::is_same_v<real_t, double>) {
    std::cout << "K(V) = " << conditionNumber(V) << std::endl;
  }

  // std::cout << V << std::endl;

  // Solve for each Lagrangian polynomial
  // Each row will store coefficients for one polynomial
  Eigen::Matrix<real_t, -1, -1> L(n, n);

  // Precompute LU decomposition of the Vandermonde matrix
  if constexpr (std::is_same_v<real_t, mpq_class>) {
    Eigen::PartialPivLU<decltype(V)> lu_decomp(V);
    for (std::size_t k = 0; k < n; ++k) {
      Eigen::Vector<real_t, -1> b = decltype(b)::Zero(n);
      b(k) = 1.0;
      L.row(k) = lu_decomp.solve(b);
    }
  } else {
    Eigen::FullPivLU<decltype(V)> lu_decomp(V);
    for (std::size_t k = 0; k < n; ++k) {
      Eigen::Vector<real_t, -1> b = decltype(b)::Zero(n);
      b(k) = 1.0;
      L.row(k) = lu_decomp.solve(b);
    }
  }

  return L;
}

template <typename real_t, std::size_t Dim>
Eigen::Vector<real_t, -1> evaluateLagrangianPolynomials(
    const Eigen::Matrix<real_t, -1, -1>& L,
    const Eigen::Vector<real_t, Dim>& x) {
  const auto n = L.rows();
  const auto degree = L.cols();

  Eigen::Vector<real_t, -1> result(n);

  for (std::size_t i = 0; i < n; ++i) {
    real_t polynomial_value = 0;

    // Evaluate the polynomial for the i-th row of L
    for (std::size_t j = 0; j < degree; ++j) {
      // Decode the monomial indices corresponding to column `j`
      const auto monomial = vulpes::monomial::getMonomial<Dim, std::size_t>(j);

      // Compute the monomial value at x
      real_t monomial_value = L(i, j);
      for (std::size_t d = 0; d < Dim; ++d) {
        monomial_value *= vmath::pow(x[d], monomial[d]);
      }

      // Add the contribution of the term to the polynomial value
      polynomial_value += monomial_value;
    }

    result(i) = polynomial_value;
  }

  return result;
}

Eigen::VectorXd gaussLobattoRoots(int N) {
  const auto qrule_gl = qrule::gmpGaussLobattoQuadrature(N, 128);
  Eigen::VectorXd result(N);
  for (int i = 0; i < N; ++i) {
    result[N - i - 1] = qrule_gl.nodes[i].point[0].get_d();
  }
  return result;
}

Eigen::VectorXd evalLegendre(const Eigen::VectorXd& x, int n) {
  static std::vector<polynomial::Polynomial<mpf_class>> legendre_polys;
  if (n >= legendre_polys.size()) {
    const auto legendre_polys_mpq =
        polynomial::buildLegendrePolynomials<mpq_class>(n + 1);
    legendre_polys.clear();
    for (const auto& poly : legendre_polys_mpq)
      legendre_polys.push_back(poly.to<mpf_class>());
  }
  Eigen::VectorXd result(x.size());
  const mpf_class normalization = ::sqrt(mpf_class(2) / mpf_class(2 * n + 1));
  for (int i = 0; i < result.size(); ++i) {
    result[i] =
        mpf_class(legendre_polys[n].evaluate(x[i]) / normalization).get_d();
  }
  return result;
};

Eigen::VectorXd warp(int N, const Eigen::VectorXd& rout) {
  Eigen::VectorXd LGLr = gaussLobattoRoots(N + 1);
  Eigen::VectorXd req = Eigen::VectorXd::LinSpaced(N + 1, -1.0, 1.0);

  Eigen::MatrixXd Veq(req.size(), N + 1);
  for (int j = 0; j <= N; ++j) {
    Veq.col(j) = evalLegendre(req, j);
  }

  int Nr = rout.size();
  Eigen::MatrixXd Pmat(N + 1, Nr);
  for (int i = 0; i <= N; ++i) {
    Pmat.row(i) = evalLegendre(rout, i);
  }

  Eigen::MatrixXd Lmat = Veq.transpose().partialPivLu().solve(Pmat);
  Eigen::VectorXd warp = Lmat.transpose() * (LGLr - req);
  Eigen::VectorXd zerof = (rout.array().abs() < 1.0 - 1e-10).cast<double>();
  Eigen::VectorXd sf = 1.0 - (zerof.array() * rout.array()).square();

  return warp.array() / sf.array() + warp.array() * (zerof.array() - 1.0);
}

std::pair<Eigen::VectorXd, Eigen::VectorXd> computeWarpAndBlend(
    int N, double alpha, const Eigen::VectorXd& L1, const Eigen::VectorXd& L2,
    const Eigen::VectorXd& L3) {
  // blend
  Eigen::VectorXd b1 = 4.0 * L2.array() * L3.array();
  Eigen::VectorXd b2 = 4.0 * L1.array() * L3.array();
  Eigen::VectorXd b3 = 4.0 * L1.array() * L2.array();

  // warp
  Eigen::VectorXd w1 = warp(N, L3 - L2);
  Eigen::VectorXd w2 = warp(N, L1 - L3);
  Eigen::VectorXd w3 = warp(N, L2 - L1);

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

std::pair<Eigen::VectorXd, Eigen::VectorXd> nodes2D(int N) {
  static constexpr double alpha_opt[16] = {
      0,      0.0000, 0.0000, 1.4152, 0.1001, 0.2751, 0.9800, 1.0999,
      1.2832, 1.3648, 1.4773, 1.4959, 1.5743, 1.5770, 1.6223, 1.6258};
  double alpha = (N < 16) ? alpha_opt[N] : 5.0 / 3.0;
  int Np = (N + 1) * (N + 2) / 2;

  Eigen::VectorXd L1(Np), L3(Np), L2(Np);
  int idx = 0;

  for (int n = 0; n <= N; ++n) {
    for (int m = 0; m <= N - n; ++m) {
      L1(idx) = static_cast<double>(n) / N;
      L3(idx) = static_cast<double>(m) / N;
      idx++;
    }
  }

  L2 = 1.0 - L1.array() - L3.array();
  Eigen::VectorXd x = -L2 + L3;
  Eigen::VectorXd y = (-L2 - L3 + 2.0 * L1) / std::sqrt(3.0);
  const auto [dx, dy] = computeWarpAndBlend(N, alpha, L1, L2, L3);
  return {x + dx, y + dy};
}

Eigen::Vector3d normalize(const Eigen::Vector3d& v) { return v / v.norm(); }

Eigen::MatrixXd equinNodes3D(int N) {
  int Np = (N + 1) * (N + 2) * (N + 3) / 6;  // total number of nodes
  Eigen::MatrixXd nodes(Np, 3);

  int sk = 0;
  for (int n = 1; n <= N + 1; ++n) {
    for (int m = 1; m <= N + 2 - n; ++m) {
      for (int q = 1; q <= N + 3 - n - m; ++q) {
        nodes(sk, 0) = -1 + (q - 1) * 2.0 / N;
        nodes(sk, 1) = -1 + (m - 1) * 2.0 / N;
        nodes(sk, 2) = -1 + (n - 1) * 2.0 / N;
        ++sk;
      }
    }
  }
  return nodes;
}

Eigen::Matrix3Xd nodes3D(int p) {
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
  static const Eigen::Vector3d t1[4] = {normalize(v2 - v1), normalize(v2 - v1),
                                        normalize(v3 - v2), normalize(v3 - v1)};
  static const Eigen::Vector3d t2[4] = {
      normalize(v3 - 0.5 * (v1 + v2)), normalize(v4 - 0.5 * (v1 + v2)),
      normalize(v4 - 0.5 * (v2 + v3)), normalize(v4 - 0.5 * (v1 + v3))};

  // Warp and blend for each face
  Eigen::Matrix<double, -1, 3> XYZ = L3 * v1.transpose() + L4 * v2.transpose() +
                                     L2 * v3.transpose() + L1 * v4.transpose();
  Eigen::Matrix<double, -1, 3> shift = decltype(shift)::Zero(nodes.rows(), 3);

  static constexpr int permutations[4][4] = {
      {0, 1, 2, 3}, {1, 0, 2, 3}, {2, 0, 3, 1}, {3, 0, 2, 1}};
  const Eigen::VectorXd* Ls[] = {&L1, &L2, &L3, &L4};
  for (int face = 0; face < 4; ++face) {
    const Eigen::VectorXd& La = *Ls[permutations[face][0]];
    const Eigen::VectorXd& Lb = *Ls[permutations[face][1]];
    const Eigen::VectorXd& Lc = *Ls[permutations[face][2]];
    const Eigen::VectorXd& Ld = *Ls[permutations[face][3]];

    const auto [warp1, warp2] = computeWarpAndBlend(p, alpha, Lb, Lc, Ld);

    Eigen::VectorXd blend = Lb.array() * Lc.array() * Ld.array();

    Eigen::VectorXd denom = (Lb.array() + 0.5 * La.array()) *
                            (Lc.array() + 0.5 * La.array()) *
                            (Ld.array() + 0.5 * La.array());

    for (int i = 0; i < denom.size(); ++i) {
      if (denom(i) > tol) {
        blend(i) =
            (1 + (alpha * La(i)) * (alpha * La(i))) * blend(i) / denom(i);
      }
    }

    shift += (blend.array() * warp1.array()).matrix() * t1[face].transpose() +
             (blend.array() * warp2.array()).matrix() * t2[face].transpose();

    for (int i = 0; i < La.size(); ++i) {
      if ((La(i) < tol) && ((Lb(i) < tol) || (Lc(i) < tol) || (Ld(i) < tol))) {
        shift.row(i) = warp1(i) * t1[face] + warp2(i) * t2[face];
        std::cout << (i + 1) << std::endl;
      }
    }
  }

  XYZ += shift;

  return XYZ.transpose();
}

TEST(FeTest, Test1) {
  // const std::size_t max_deg = 3;

  // using real_t = mpf_class;
  // mpf_set_default_prec(128);
  // constexpr std::size_t dim = 3;
  // for (std::size_t i = 0; i < max_deg; ++i) {
  //   const auto deg = i + 1;
  //   const auto deg1 = deg + 1;
  //   std::vector<Eigen::Vector<real_t, dim>> linspace;
  //   for (std::size_t j = 0; j < vmath::pow(deg1, dim); ++j) {
  //     Eigen::Vector<real_t, dim> pt;

  //     std::size_t idx = j;
  //     std::size_t idx_sum = 0;
  //     for (std::size_t d = 0; d < dim; ++d) {
  //       const auto idx_d = idx % deg1;
  //       idx_sum += idx_d;
  //       pt[d] = real_t(idx_d) / real_t(deg);
  //       idx /= deg1;
  //     }
  //     if (idx_sum > deg) {
  //       continue;
  //     }
  //     linspace.push_back(pt);
  //   }
  //   const auto L = computeLagrangianPolynomials<real_t, dim>(linspace);
  //   // std::cout << L << std::endl;

  //   for (std::size_t j = 0; j < linspace.size(); ++j) {
  //     const auto eval =
  //         evaluateLagrangianPolynomials<real_t, dim>(L, linspace[j]);
  //     Eigen::Vector<real_t, -1> ex_eval =
  //         Eigen::Vector<real_t, -1>::Zero(eval.size());
  //     ex_eval(j) = real_t(1);
  //     std::cout << (eval - ex_eval).cwiseAbs().maxCoeff() << std::endl;
  //   }
  //   std::cout << "------------------------" << std::endl;
  // }

  for (int i = 1; i < 5; ++i) {
    // const auto xy = nodes2D(i);
    // std::cout << xy.first.transpose() << std::endl;
    // std::cout << xy.second.transpose() << std::endl;
    // std::cout << "----------------" << std::endl;
    const auto xyz = nodes3D(i);
    std::cout << xyz << std::endl;
    std::cout << "----------------" << std::endl;
  }
}
}  // namespace fe

}  // namespace vulpes