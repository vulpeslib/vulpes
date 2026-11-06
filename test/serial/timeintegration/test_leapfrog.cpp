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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// Tests of timeintegration::LeapfrogSolver on a tiny semi-discrete wave
// equation: P1 finite elements on (0, 1) with 3 interior nodes,
//   M u'' + A u = F(t),
// M = h/6 tridiag(1, 4, 1), A = 1/h tridiag(-1, 2, -1).
// F is computed from the exact solution.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/timeintegration/leapfrog.hpp"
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
using TimeStepper = LeapfrogSolver;

constexpr PetscInt n = 3;
constexpr double h = 1.0 / (n + 1);

struct Testcase {
  std::function<EigenVector(double)> u;
  std::function<EigenVector(double)> du;
  std::function<EigenVector(double)> ddu;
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

// Spatial shape of the exact solutions
EigenVector shape() {
  EigenVector phi(n);
  phi << 1.0, 2.0, 0.5;
  return phi;
}

// u is quadratic in time: the scheme is exact
Testcase quadraticInTime() {
  return {
      [](double t) -> EigenVector { return (1.0 + t + t * t) * shape(); },
      [](double t) -> EigenVector { return (1.0 + 2.0 * t) * shape(); },
      [](double) -> EigenVector { return 2.0 * shape(); }};
}

Testcase oscillating() {
  constexpr double omega = 2.0 * M_PI;
  return {
      [=](double t) -> EigenVector { return std::cos(omega * t) * shape(); },
      [=](double t) -> EigenVector {
        return -omega * std::sin(omega * t) * shape();
      },
      [=](double t) -> EigenVector {
        return -omega * omega * std::cos(omega * t) * shape();
      }};
}

// The pieces of the problem in the form required by the time stepper
struct Problem {
  Problem(const Testcase& tc, double t0)
      : M(n, n),
        A(n, n),
        u0(std::pair<PetscInt, PetscInt>{n, n}),
        v0(std::pair<PetscInt, PetscInt>{n, n}) {
    copyToPetsc(massMatrix(), M);
    copyToPetsc(stiffnessMatrix(), A);
    copyToPetsc(tc.u(t0), u0);
    copyToPetsc(tc.du(t0), v0);
    force_func = [tc](double t, la::Vector& f) {
      f.zero();
      copyToPetsc(
          EigenVector(massMatrix() * tc.ddu(t) + stiffnessMatrix() * tc.u(t)),
          f);
    };
  }

  la::SparseMatrix M;
  la::SparseMatrix A;
  la::Vector u0;
  la::Vector v0;
  TimeStepper::ForceFunc force_func;
};

struct Errors {
  double u;
  double v;
};

// Max-norm of the errors at the final time
Errors solveAndComputeError(const Testcase& tc, double dt, PetscInt n_steps) {
  Problem problem(tc, 0.0);
  const double final_time = n_steps * dt;
  TimeStepper time_stepper(
      dt, 0.0, final_time, problem.A, problem.M, problem.u0, problem.v0,
      problem.force_func);
  for (PetscInt step = 0; step < n_steps; ++step) {
    time_stepper.step();
  }
  return {
      (toEigen(time_stepper.getSolution()) - tc.u(final_time))
          .lpNorm<Eigen::Infinity>(),
      (toEigen(time_stepper.getVelocity()) - tc.du(final_time))
          .lpNorm<Eigen::Infinity>()};
}

// M and A are tridiagonal and constant along their diagonals, so they share
// their eigenvectors
double largestEigenvalue() {
  const double cos_theta = std::cos(n * M_PI / (n + 1));
  return (2.0 - 2.0 * cos_theta) / h / ((4.0 + 2.0 * cos_theta) * h / 6.0);
}

// Largest deviation from the initial energy, relative to it, in the two halves
// of an unforced run
std::pair<double, double> energyDeviation(double dt, PetscInt n_steps) {
  la::SparseMatrix M(n, n);
  la::SparseMatrix A(n, n);
  la::Vector u0(std::pair<PetscInt, PetscInt>{n, n});
  la::Vector v0(std::pair<PetscInt, PetscInt>{n, n});
  const EigenMatrix M_eig = massMatrix();
  const EigenMatrix A_eig = stiffnessMatrix();
  copyToPetsc(M_eig, M);
  copyToPetsc(A_eig, A);
  copyToPetsc(EigenVector(shape()), u0);
  EigenVector v_eig(n);
  v_eig << -1.0, 3.0, 2.0;
  copyToPetsc(v_eig, v0);

  const auto energy = [&](const EigenVector& u, const EigenVector& v) {
    return 0.5 * v.dot(M_eig * v) + 0.5 * u.dot(A_eig * u);
  };
  const double e0 = energy(shape(), v_eig);

  TimeStepper time_stepper(
      dt, 0.0, n_steps * dt, A, M, u0, v0,
      [](double, la::Vector& f) { f.zero(); });
  std::pair<double, double> deviation{0.0, 0.0};
  for (PetscInt step = 0; step < n_steps; ++step) {
    time_stepper.step();
    const double e = energy(
        toEigen(time_stepper.getSolution()),
        toEigen(time_stepper.getVelocity()));
    auto& half = step < n_steps / 2 ? deviation.first : deviation.second;
    half = std::max(half, std::abs(e - e0) / e0);
  }
  return deviation;
}

}  // namespace

TEST(Leapfrog, ExactForQuadraticInTime) {
  const Testcase tc = quadraticInTime();
  const Errors errors = solveAndComputeError(tc, 0.01, 50);
  EXPECT_LT(errors.u, 1e-11);
  EXPECT_LT(errors.v, 1e-11);
}

TEST(Leapfrog, SecondOrder) {
  const Testcase tc = oscillating();
  std::vector<Errors> errors;
  PetscInt n_steps = 20;
  for (int lvl = 0; lvl < 4; ++lvl) {
    errors.push_back(solveAndComputeError(tc, 1.0 / n_steps, n_steps));
    n_steps *= 2;
  }
  for (std::size_t lvl = 1; lvl < errors.size(); ++lvl) {
    EXPECT_NEAR(std::log2(errors[lvl - 1].u / errors[lvl].u), 2.0, 0.1);
    EXPECT_NEAR(std::log2(errors[lvl - 1].v / errors[lvl].v), 2.0, 0.1);
  }
}

TEST(Leapfrog, TimeAndInitialConditions) {
  const Testcase tc = quadraticInTime();
  const double t0 = 0.3;
  const double dt = 0.01;
  const PetscInt n_steps = 40;
  Problem problem(tc, t0);
  TimeStepper time_stepper(
      dt, t0, t0 + n_steps * dt, problem.A, problem.M, problem.u0, problem.v0,
      problem.force_func);

  EXPECT_EQ(time_stepper.time(), t0);
  EXPECT_NEAR(
      (toEigen(time_stepper.getVelocity()) - tc.du(t0))
          .lpNorm<Eigen::Infinity>(),
      0.0, 1e-13);
  for (PetscInt step = 0; step < n_steps; ++step) {
    time_stepper.step();
  }
  EXPECT_EQ(time_stepper.time(), t0 + n_steps * dt);
  EXPECT_EQ(time_stepper.finalTime(), t0 + n_steps * dt);
  // the forcing is evaluated at the times of the shifted interval
  const double t = time_stepper.time();
  EXPECT_LT(
      (toEigen(time_stepper.getSolution()) - tc.u(t)).lpNorm<Eigen::Infinity>(),
      1e-11);
}

TEST(Leapfrog, EnergyDoesNotDrift) {
  const auto coarse = energyDeviation(0.02, 1000);
  const auto fine = energyDeviation(0.01, 2000);
  // bounded over the whole run, of order h^2
  EXPECT_LT(coarse.second, 1.2 * coarse.first);
  EXPECT_LT(fine.second, 1.2 * fine.first);
  EXPECT_NEAR(std::log2(coarse.first / fine.first), 2.0, 0.2);
}

TEST(Leapfrog, StabilityLimit) {
  const double dt_limit = 2.0 / std::sqrt(largestEigenvalue());
  const auto growth = [](double dt) {
    la::SparseMatrix M(n, n);
    la::SparseMatrix A(n, n);
    la::Vector u0(std::pair<PetscInt, PetscInt>{n, n});
    la::Vector v0(std::pair<PetscInt, PetscInt>{n, n});
    copyToPetsc(massMatrix(), M);
    copyToPetsc(stiffnessMatrix(), A);
    EigenVector u_eig(n);
    u_eig << 1.0, -1.0, 1.0;
    copyToPetsc(u_eig, u0);
    v0.zero();
    const PetscInt n_steps = 200;
    TimeStepper time_stepper(
        dt, 0.0, n_steps * dt, A, M, u0, v0,
        [](double, la::Vector& f) { f.zero(); });
    for (PetscInt step = 0; step < n_steps; ++step) {
      time_stepper.step();
    }
    return toEigen(time_stepper.getSolution()).norm() / u_eig.norm();
  };
  EXPECT_LT(growth(0.99 * dt_limit), 100.0);
  EXPECT_GT(growth(1.01 * dt_limit), 1e6);
}

TEST(Leapfrog, SolverTypesAgree) {
  const Testcase tc = oscillating();
  const double dt = 0.01;
  const PetscInt n_steps = 100;
  Problem problem(tc, 0.0);
  TimeStepper mumps(
      dt, 0.0, n_steps * dt, problem.A, problem.M, problem.u0, problem.v0,
      problem.force_func);
  TimeStepper lu(
      dt, 0.0, n_steps * dt, problem.A, problem.M, problem.u0, problem.v0,
      problem.force_func);
  lu.setSolverType(la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
  for (PetscInt step = 0; step < n_steps; ++step) {
    mumps.step();
    lu.step();
  }
  EXPECT_NEAR(
      (toEigen(mumps.getSolution()) - toEigen(lu.getSolution()))
          .lpNorm<Eigen::Infinity>(),
      0.0, 1e-12);
}

}  // namespace timeintegration
}  // namespace vulpes
