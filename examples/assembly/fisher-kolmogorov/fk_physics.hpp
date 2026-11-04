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

// Author: Nicola De March <nicola.demarch@polimi.it>

// Physics of the (modified) Fisher-Kolmogorov problem
//   du/dt - div(D grad u) - R(u) = f   in Omega x (0, T]
//   R(u) = alpha u - alpha u^2      (Fisher-Kolmogorov)
//   R(u) = alpha |u| - alpha |u| u  (modified, 'modified_fk' = true)
// with a constant, possibly anisotropic, diffusion tensor
//   D = d_ext I + d_axn a a^T,   a = 'fiber_direction' (normalised).
//
// 'problem' selects the exact solution / data:
//  - "travelling_wave": planar travelling wave of Fisher-KPP (Ablowitz,
//    Zeppetella 1979)
//      u = (1 + exp(k z))^{-2},  z = n . x - x_0 - c t,
//      k = sqrt(alpha / (6 d_n)),  c = 5 sqrt(alpha d_n / 6),
//    n = 'wave_direction', x_0 = 'wave_position', d_n = n^T D n. Since
//    u > 0, it is exact also for the modified model; f = 0. Dirichlet data
//    u = u_exact (Nitsche).
//  - "seed": Gaussian seed u0 = exp(-|x - seed_center|^2 / (2 seed_sigma^2)),
//    homogeneous Neumann data, f = 0, no exact solution.
//  - "sine": u = prod_d sin(k pi xi_d) exp(-t), k = 'frequency';
//  - "linear" (patch test): u = 1 + sum_d (d + 1) xi_d, stationary,
//    with xi_d = (x_d - m_d) / (M_d - m_d) the coordinates normalised on the
//    mesh bounding box [m, M]. f is computed from the exact solution and
//    Dirichlet data u = u_exact are imposed.

#ifndef VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_PHYSICS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_PHYSICS_HPP_

#include <algorithm>
#include <cmath>
#include <string>

#include <Eigen/Dense>

#include "vulpes/utils/pcout.hpp"

namespace fk_example {

// Compile-time configuration of the problem: edit the two constants below
// and recompile. Every branch on them is resolved with 'if constexpr', so
// they cost nothing at run time.

// Space dimension: 2 or 3
inline constexpr std::size_t dim = 3;

// false: Fisher-Kolmogorov
//   du/dt - div(D grad u) = alpha u - alpha u^2
// true:  modified Fisher-Kolmogorov
//   du/dt - div(D grad u) = alpha |u| - alpha |u|*u
inline constexpr bool modified_fk = false;

static_assert(dim == 2 || dim == 3, "dim must be 2 or 3");

using VectorD = Eigen::Vector<double, dim>;
using MatrixD = Eigen::Matrix<double, dim, dim>;

// Physical parameters, read from the settings file (fk_settings.hpp)
struct FKParameters {
  double alpha;
  double d_ext;
  double d_axn;
  VectorD fiber_direction;
  // "travelling_wave", "seed", "sine" or "linear"
  std::string problem;
  // Travelling wave
  VectorD wave_direction;
  double wave_position;
  // Initial seed
  VectorD seed_center;
  double seed_sigma;
  // Sine
  double frequency;
};

class FKPhysics {
 public:
  // bb_min, bb_max: bounding box of the mesh (used by "sine" and "linear")
  FKPhysics(const FKParameters& s, const VectorD& bb_min, const VectorD& bb_max)
      : m_alpha(s.alpha),
        m_D(s.d_ext * MatrixD::Identity() +
            s.d_axn * s.fiber_direction * s.fiber_direction.transpose()),
        m_d_max(s.d_ext + s.d_axn),
        m_problem(problemFromName(s.problem)),
        m_n_wave(s.wave_direction),
        m_x0_wave(s.wave_position),
        m_d_n(m_n_wave.dot(m_D * m_n_wave)),
        m_k_wave(std::sqrt(std::max(s.alpha, 0.0) / (6.0 * m_d_n))),
        m_c_wave(5.0 * std::sqrt(std::max(s.alpha, 0.0) * m_d_n / 6.0)),
        m_seed_center(s.seed_center),
        m_two_sigma2(2.0 * s.seed_sigma * s.seed_sigma),
        m_k_pi(s.frequency * M_PI),
        m_bb_min(bb_min),
        m_length(bb_max - bb_min) {}

  double alpha() const { return m_alpha; }
  const MatrixD& D() const { return m_D; }
  // Largest eigenvalue of D, scales the SIP penalty
  double dMax() const { return m_d_max; }

  bool hasExactSolution() const { return m_problem != Problem::Seed; }
  // Nitsche Dirichlet data u = u_exact on the boundary; otherwise homogeneous
  // Neumann data (no flux)
  bool dirichletBoundary() const { return hasExactSolution(); }
  // Whether f is not identically zero (the volume term is assembled only in
  // this case)
  bool hasForcing() const {
    return m_problem == Problem::Sine || m_problem == Problem::Linear;
  }

  // R(u)
  double reaction(double u) const {
    if constexpr (modified_fk) {
      return m_alpha * std::abs(u) - m_alpha * std::abs(u) * u;
    } else {
      return m_alpha * u - m_alpha * u * u;
    }
  }

  double u0(const VectorD& pt) const {
    if (m_problem == Problem::Seed) {
      return std::exp(-(pt - m_seed_center).squaredNorm() / m_two_sigma2);
    }
    return uExact(pt, 0.0);
  }

  double uExact(const VectorD& pt, double t) const {
    switch (m_problem) {
      case Problem::TravellingWave: {
        const double sw = waveS(pt, t);
        return sw * sw;
      }
      case Problem::Sine:
        return sineProduct(xi(pt)) * std::exp(-t);
      case Problem::Linear: {
        double u = 1.0;
        const VectorD x = xi(pt);
        for (std::size_t d = 0; d < dim; ++d) {
          u += (d + 1.0) * x[d];
        }
        return u;
      }
      case Problem::Seed:
        break;
    }
    return 0.0;
  }

  VectorD gradExact(const VectorD& pt, double t) const {
    switch (m_problem) {
      case Problem::TravellingWave: {
        // u' = -2 k s^2 (1 - s)
        const double sw = waveS(pt, t);
        return -2.0 * m_k_wave * sw * sw * (1.0 - sw) * m_n_wave;
      }
      case Problem::Sine: {
        const VectorD x = xi(pt);
        VectorD g;
        for (std::size_t i = 0; i < dim; ++i) {
          g[i] = m_k_pi / m_length[i] * std::cos(m_k_pi * x[i]) *
                 sineProduct(x, i);
        }
        return std::exp(-t) * g;
      }
      case Problem::Linear: {
        VectorD g;
        for (std::size_t d = 0; d < dim; ++d) {
          g[d] = (d + 1.0) / m_length[d];
        }
        return g;
      }
      case Problem::Seed:
        break;
    }
    return VectorD::Zero();
  }

  // f = du/dt - div(D grad u) - R(u), evaluated on the exact solution
  double forcing(const VectorD& pt, double t) const {
    return duDtExact(pt, t) - divDGradExact(pt, t) - reaction(uExact(pt, t));
  }

  // Position of the front (u = 1/4) along the wave direction
  double frontPosition(double t) const { return m_x0_wave + m_c_wave * t; }

  void printInfo() const {
    if (m_problem == Problem::TravellingWave) {
      pcout << "Travelling wave: d_n = n^T D n = " << m_d_n
            << ", k = " << m_k_wave << " (thickness 1/k = " << 1.0 / m_k_wave
            << "), speed c = " << m_c_wave
            << ", front (u = 1/4) at n.x = " << m_x0_wave << " + " << m_c_wave
            << " t" << std::endl;
    }
  }

 private:
  enum class Problem { TravellingWave, Seed, Sine, Linear };

  static Problem problemFromName(const std::string& name) {
    if (name == "seed") {
      return Problem::Seed;
    }
    if (name == "sine") {
      return Problem::Sine;
    }
    if (name == "linear") {
      return Problem::Linear;
    }
    return Problem::TravellingWave;
  }

  VectorD xi(const VectorD& pt) const {
    return (pt - m_bb_min).cwiseQuotient(m_length);
  }

  // prod_d sin(k pi x_d), skipping the directions skip1 and skip2
  double sineProduct(
      const VectorD& x,
      std::size_t skip1 = dim,
      std::size_t skip2 = dim) const {
    double p = 1.0;
    for (std::size_t d = 0; d < dim; ++d) {
      if (d != skip1 && d != skip2) {
        p *= std::sin(m_k_pi * x[d]);
      }
    }
    return p;
  }

  // Travelling wave: u = s^2 with s = 1 / (1 + exp(k z)), computed without
  // overflow
  double waveS(const VectorD& pt, double t) const {
    const double kz = m_k_wave * (m_n_wave.dot(pt) - m_x0_wave - m_c_wave * t);
    if (kz > 0.0) {
      const double em = std::exp(-kz);
      return em / (1.0 + em);
    }
    return 1.0 / (1.0 + std::exp(kz));
  }

  double duDtExact(const VectorD& pt, double t) const {
    switch (m_problem) {
      case Problem::TravellingWave: {
        // du/dt = -c u'
        const double sw = waveS(pt, t);
        return 2.0 * m_c_wave * m_k_wave * sw * sw * (1.0 - sw);
      }
      case Problem::Sine:
        return -uExact(pt, t);
      case Problem::Linear:
      case Problem::Seed:
        break;
    }
    return 0.0;
  }

  // div(D grad u) = D : Hess(u)
  double divDGradExact(const VectorD& pt, double t) const {
    switch (m_problem) {
      case Problem::TravellingWave: {
        // d_n u'' with u'' = 2 k^2 s^2 (1 - s) (2 - 3 s)
        const double sw = waveS(pt, t);
        return m_d_n * 2.0 * m_k_wave * m_k_wave * sw * sw * (1.0 - sw) *
               (2.0 - 3.0 * sw);
      }
      case Problem::Sine: {
        const VectorD x = xi(pt);
        const VectorD w = m_k_pi * m_length.cwiseInverse();
        MatrixD H;
        for (std::size_t i = 0; i < dim; ++i) {
          for (std::size_t j = 0; j < dim; ++j) {
            if (i == j) {
              H(i, i) = -w[i] * w[i] * sineProduct(x);
            } else {
              H(i, j) = w[i] * w[j] * std::cos(m_k_pi * x[i]) *
                        std::cos(m_k_pi * x[j]) * sineProduct(x, i, j);
            }
          }
        }
        return std::exp(-t) * (m_D.array() * H.array()).sum();
      }
      case Problem::Linear:
      case Problem::Seed:
        break;
    }
    return 0.0;
  }

  const double m_alpha;
  const MatrixD m_D;
  const double m_d_max;
  const Problem m_problem;
  // Travelling wave
  const VectorD m_n_wave;
  const double m_x0_wave;
  const double m_d_n;
  const double m_k_wave;
  const double m_c_wave;
  // Seed
  const VectorD m_seed_center;
  const double m_two_sigma2;
  // Sine / linear
  const double m_k_pi;
  const VectorD m_bb_min;
  const VectorD m_length;
};

}  // namespace fk_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_FISHER_KOLMOGOROV_NEW_FK_PHYSICS_HPP_
