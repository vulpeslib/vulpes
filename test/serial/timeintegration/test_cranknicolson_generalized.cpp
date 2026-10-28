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

// Tests of timeintegration::CrankNicolsonGeneralized on a tiny semi-discrete
// heat equation: P1 finite elements on (0, 1) with 3 interior nodes,
//   M u' + A u + R(u) = F(t),
// M = h/6 tridiag(1, 4, 1), A = 1/h tridiag(-1, 2, -1) and
//  - linear: R(u) = 0;
//  - fk:     R(u) = -alpha M u + alpha h diag(u) u
//            (alpha M u implicit in the linear operator,
//            N(u*) = alpha h diag(u*));
//  - mfk:    R(u) = -alpha M |u| + alpha h diag(|u|) u
//            (g(u*) = alpha M |u*|, N(u*) = alpha h diag(|u*|)),
// i.e. the same ODE as fk for u > 0 (h diag(u) is the lumped mass of u).
// F is computed from the exact solution.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <iostream>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/timeintegration/cranknicolson_generalized.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {
namespace timeintegration {

namespace {

using EigenVector = Eigen::VectorXd;
using EigenMatrix = Eigen::MatrixXd;
using TimeStepper = CrankNicolsonGeneralized;

constexpr PetscInt n = 3;
constexpr double h = 1.0 / (n + 1);
constexpr double alpha = 1.0;
constexpr double final_time = 1.0;

enum class Model { Linear, FK, MFK };

struct Testcase {
  Model model;
  std::function<EigenVector(double)> u;
  std::function<EigenVector(double)> du;
};

EigenMatrix massMatrix() {
  EigenMatrix M = EigenMatrix::Zero(n, n);
  for (PetscInt i = 0; i < n; ++i) {
    M(i, i) = 4.0 * h / 6.0;
    if (i > 0) {
      M(i, i - 1) = h / 6.0;
      M(i - 1, i) = h / 6.0;
    }
  }
  return M;
}

EigenMatrix stiffnessMatrix() {
  EigenMatrix A = EigenMatrix::Zero(n, n);
  for (PetscInt i = 0; i < n; ++i) {
    A(i, i) = 2.0 / h;
    if (i > 0) {
      A(i, i - 1) = -1.0 / h;
      A(i - 1, i) = -1.0 / h;
    }
  }
  return A;
}

// Nodal coordinates of the interior nodes
EigenVector nodes() {
  return EigenVector::LinSpaced(n, h, 1.0 - h);
}

void copyToPetsc(const EigenMatrix& in, la::SparseMatrix& out) {
  for (PetscInt i = 0; i < n; ++i) {
    for (PetscInt j = 0; j < n; ++j) {
      if (in(i, j) != 0.0) {
        out.insertValue(in(i, j), i, j);
      }
    }
  }
  out.compress();
}

void copyToPetsc(const EigenVector& in, la::Vector& out) {
  for (PetscInt i = 0; i < n; ++i) {
    out.setValue(i, in(i));
  }
  out.compress();
}

EigenVector toEigen(const la::Vector& v) {
  return v.toEigenMap();
}

// F = M u' + A u + R(u) at time t
EigenVector force(const Testcase& tc, double t) {
  const EigenMatrix M = massMatrix();
  const EigenVector u = tc.u(t);
  EigenVector f = M * tc.du(t) + stiffnessMatrix() * u;
  if (tc.model != Model::Linear) {
    f += -alpha * M * u.cwiseAbs() +
         alpha * h * u.cwiseAbs().cwiseProduct(u);
  }
  return f;
}

// The pieces of the problem in the form required by the time stepper
struct Problem {
  Problem(const Testcase& tc)
      : M(n, n), lin_op(n, n), u0(std::pair<PetscInt, PetscInt>{n, n}) {
    const EigenMatrix M_eig = massMatrix();
    EigenMatrix A_eig = stiffnessMatrix();
    if (tc.model == Model::FK) {
      A_eig -= alpha * M_eig;
    }
    copyToPetsc(M_eig, M);
    copyToPetsc(A_eig, lin_op);
    copyToPetsc(tc.u(0.0), u0);

    force_func = [tc](double t, la::Vector& f) {
      f.zero();
      copyToPetsc(force(tc, t), f);
    };
    if (tc.model == Model::FK) {
      linearize_func = [](double,
                          const la::Vector& u_star,
                          la::SparseMatrix& nl_matrix,
                          la::Vector&) {
        const EigenVector us = toEigen(u_star);
        for (PetscInt i = 0; i < n; ++i) {
          nl_matrix.insertValue(alpha * h * us(i), i, i);
        }
      };
    } else if (tc.model == Model::MFK) {
      linearize_func = [](double,
                          const la::Vector& u_star,
                          la::SparseMatrix& nl_matrix,
                          la::Vector& nl_vector) {
        const EigenVector us = toEigen(u_star).cwiseAbs();
        const EigenVector g = alpha * massMatrix() * us;
        for (PetscInt i = 0; i < n; ++i) {
          nl_matrix.insertValue(alpha * h * us(i), i, i);
          nl_vector.setValue(i, g(i), ADD_VALUES);
        }
      };
    }
  }

  la::SparseMatrix M;
  la::SparseMatrix lin_op;
  la::Vector u0;
  TimeStepper::ForceFunc force_func;
  TimeStepper::LinearizeFunc linearize_func;
};

PetscInt nSteps(double dt) {
  return static_cast<PetscInt>(std::llround(final_time / dt));
}

// Max-norm of the error at the final time
double solveAndComputeError(
    const Testcase& tc, double dt, PetscInt picard_iterations = 0) {
  Problem problem(tc);
  TimeStepper time_stepper(
      dt, 0.0, final_time, problem.lin_op, problem.M, problem.u0,
      problem.force_func, problem.linearize_func);
  time_stepper.setPicard(picard_iterations, 1e-13);
  for (PetscInt step = 0; step < nSteps(dt); ++step) {
    time_stepper.step();
    if (picard_iterations > 0) {
      // the fixed point converges well before the maximum
      EXPECT_GT(time_stepper.lastPicardIterations(), 0);
      EXPECT_LT(time_stepper.lastPicardIterations(), picard_iterations);
    }
  }
  EXPECT_NEAR(time_stepper.time(), final_time, 1e-12);
  return (toEigen(time_stepper.getSolution()) - tc.u(final_time))
      .lpNorm<Eigen::Infinity>();
}

// Errors halving dt, the estimated order must be about 2
void checkSecondOrder(const Testcase& tc, PetscInt picard_iterations = 0) {
  std::vector<double> errors;
  double dt = 0.05;
  for (int lvl = 0; lvl < 4; ++lvl) {
    errors.push_back(solveAndComputeError(tc, dt, picard_iterations));
    dt /= 2.0;
  }
  for (std::size_t i = 1; i < errors.size(); ++i) {
    const double order = std::log2(errors[i - 1] / errors[i]);
    std::cout << "error " << errors[i] << ", order " << order << std::endl;
    EXPECT_GT(order, 1.9);
    EXPECT_LT(order, 2.2);
  }
}

// u_i(t) = e^{-t} (2 + x_i) > 0
Testcase exponentialTestcase(Model model) {
  const EigenVector x = nodes();
  return Testcase{
      .model = model,
      .u = [x](double t) -> EigenVector {
        return std::exp(-t) * (2.0 + x.array()).matrix();
      },
      .du = [x](double t) -> EigenVector {
        return -std::exp(-t) * (2.0 + x.array()).matrix();
      },
  };
}

}  // namespace

// CN is exact when the solution is quadratic in time
TEST(CrankNicolsonGeneralized, LinearQuadraticInTimeIsExact) {
  const EigenVector x = nodes();
  const Testcase tc{
      .model = Model::Linear,
      .u = [x](double t) -> EigenVector {
        return (1.0 + x.array() + (2.0 - x.array()) * t +
                3.0 * x.array().square() * t * t)
            .matrix();
      },
      .du = [x](double t) -> EigenVector {
        return (2.0 - x.array() + 6.0 * x.array().square() * t).matrix();
      },
  };
  for (const double dt : {0.1, 0.25}) {
    EXPECT_LT(solveAndComputeError(tc, dt), 1e-12);
  }
}

TEST(CrankNicolsonGeneralized, LinearSecondOrder) {
  checkSecondOrder(exponentialTestcase(Model::Linear));
}

TEST(CrankNicolsonGeneralized, FisherKolmogorovSecondOrder) {
  checkSecondOrder(exponentialTestcase(Model::FK));
}

TEST(CrankNicolsonGeneralized, ModifiedFisherKolmogorovSecondOrder) {
  checkSecondOrder(exponentialTestcase(Model::MFK));
}

TEST(CrankNicolsonGeneralized, FisherKolmogorovPicardSecondOrder) {
  checkSecondOrder(exponentialTestcase(Model::FK), 20);
}

TEST(CrankNicolsonGeneralized, ModifiedFisherKolmogorovPicardSecondOrder) {
  checkSecondOrder(exponentialTestcase(Model::MFK), 20);
}

// A single AssembleFunc gives the same solution as ForceFunc + LinearizeFunc
TEST(CrankNicolsonGeneralized, AssembleFuncEqualsSeparateCallbacks) {
  const Testcase tc = exponentialTestcase(Model::MFK);
  const double dt = 0.05;
  Problem problem(tc);

  const auto assemble_func = [&](double t_force,
                                 double t_half,
                                 const la::Vector& u_star,
                                 const TimeStepper::Terms& terms) {
    if (terms.force) {
      problem.force_func(t_force, *terms.force);
    }
    if (terms.nl_matrix) {
      problem.linearize_func(
          t_half, u_star, *terms.nl_matrix, *terms.nl_vector);
    }
  };
  TimeStepper single(
      dt, 0.0, final_time, problem.lin_op, problem.M, problem.u0, assemble_func,
      true);
  TimeStepper separate(
      dt, 0.0, final_time, problem.lin_op, problem.M, problem.u0,
      problem.force_func, problem.linearize_func);
  for (PetscInt step = 0; step < nSteps(dt); ++step) {
    single.step();
    separate.step();
    EXPECT_LT(
        (toEigen(single.getSolution()) - toEigen(separate.getSolution()))
            .lpNorm<Eigen::Infinity>(),
        1e-14);
  }
}

}  // namespace timeintegration
}  // namespace vulpes
