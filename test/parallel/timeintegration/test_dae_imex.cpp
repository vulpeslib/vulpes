// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include <gtest/gtest.h>

#include <cstddef>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "vulpes/timeintegration/butcher_tables.hpp"
#include "vulpes/timeintegration/dae/imex.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}

namespace vulpes {
namespace timeintegration {

namespace internal {
using Vector = Eigen::VectorXd;

struct TestcaseODE {
  const std::function<Vector(double, const Vector&)> force;
  const Eigen::MatrixXd linear_part_force;
  const std::function<Vector(double, const Vector&)> nonlinear_part_force;
  const std::function<Vector(double)> solution;
  const std::size_t dim;
  const std::string name;
  const double initial_time;
  const double final_time;
};

std::vector<TestcaseODE> testcases = {
    TestcaseODE{
        .force = [](double, const Vector& y) { return -2.0 * y; },
        .linear_part_force = Eigen::MatrixXd::Constant(1, 1, -2.0),
        .nonlinear_part_force = nullptr,
        .solution =
            [](double t) { return Vector::Constant(1, std::exp(-2 * t)); },
        .dim = 1,
        .name = "linear",
        .initial_time = 0.0,
        .final_time = 1.0,
    },
    TestcaseODE{
        .force =
            [](double t, const Vector&) {
              return Vector::Constant(
                  1, 7 * std::pow(t, 6) + 5 * std::pow(t, 3) + 3 * t * t +
                         2 * t + 1);
            },
        .linear_part_force = Eigen::MatrixXd::Zero(1, 1),
        .nonlinear_part_force =
            [](double t, const Vector&) {
              return Vector::Constant(
                  1, 7 * std::pow(t, 6) + 5 * std::pow(t, 3) + 3 * t * t +
                         2 * t + 1);
            },
        .solution =
            [](double t) {
              return Vector::Constant(
                  1, std::pow(t, 7) + (5.0 / 4) * std::pow(t, 4) + t * t * t +
                         t * t + t);
            },
        .dim = 1,
        .name = "time",
        .initial_time = 0.0,
        .final_time = 1.0,
    },
    TestcaseODE{
        .force = [](double, const Vector& y) { return y.cwiseSquare(); },
        .linear_part_force = Eigen::MatrixXd::Zero(1, 1),
        .nonlinear_part_force = [](double,
                                   const Vector& y) { return y.cwiseSquare(); },
        .solution = [](double t) { return Vector::Constant(1, 1.0 / (1 - t)); },
        .dim = 1,
        .name = "nonlinear",
        .initial_time = 0.0,
        .final_time = 0.9,
    },
    TestcaseODE{
        .force =
            [](double, const Vector& y) {
              return (y.cwiseSquare() + y).array() + 1.0;
            },
        .linear_part_force = Eigen::MatrixXd::Ones(1, 1),
        .nonlinear_part_force =
            [](double, const Vector& y) {
              return y.cwiseSquare().array() + 1.0;
            },
        .solution =
            [](double t) {
              return Vector::Constant(
                  1, 0.5 * (std::sqrt(3) * std::tan(0.5 * std::sqrt(3) * t) -
                            1.0));
            },
        .dim = 1,
        .name = "riccati",
        .initial_time = 0.0,
        .final_time = 1.5,
    },
    TestcaseODE{
        .force =
            [](double, const Vector& y) {
              return (Vector(2) << (y(0) + y(1)), (y(1) - y(0))).finished();
            },
        .linear_part_force = (Eigen::MatrixXd(2, 2) << 1, 1, -1, 1).finished(),
        .nonlinear_part_force = nullptr,
        .solution = [](double t) -> Vector {
          return (Vector(2) << (std::exp(t) * (2 * std::sin(t) + std::cos(t))),
                  (std::exp(t) * (2 * std::cos(t) - std::sin(t))))
              .finished();
        },
        .dim = 2,
        .name = "linear-system",
        .initial_time = 0.0,
        .final_time = 2.0,
    },
    TestcaseODE{
        .force =
            [](double t, const Vector& y) {
              return (Vector(2) << (y(1) * y(1) + t), (y(1) + t * t))
                  .finished();
            },
        .linear_part_force = (Eigen::MatrixXd(2, 2) << 0, 0, 0, 1).finished(),
        .nonlinear_part_force =
            [](double t, const Vector& y) {
              return (Vector(2) << (y(1) * y(1) + t), (t * t)).finished();
            },
        .solution = [](double t) -> Vector {
          return (Vector(2)
                      << (t * t * (9. / 2. - 2. * std::exp(t)) +
                          0.5 * std::exp(t) * (std::exp(t) - 8) +
                          std::pow(t, 5) / 5 + std::pow(t, 4) +
                          (8 * t * t * t) / 3 + 4 * t),
                  (std::exp(t) - t * t - 2 * t - 2))
              .finished();
        },
        .dim = 2,
        .name = "system",
        .initial_time = 0.0,
        .final_time = 1.5,
    },
};

enum TestMode { Splitted, FullyNonlinear };

// All entries of a distributed vector, on every rank
Vector gatherAll(const la::Vector& v) {
  VecScatter scatter;
  Vec all;
  PetscCallAbortWorld(
      VecScatterCreateToAll(v.getPetscVector(), &scatter, &all));
  PetscCallAbortWorld(VecScatterBegin(
      scatter, v.getPetscVector(), all, INSERT_VALUES, SCATTER_FORWARD));
  PetscCallAbortWorld(VecScatterEnd(
      scatter, v.getPetscVector(), all, INSERT_VALUES, SCATTER_FORWARD));
  PetscInt size;
  PetscCallAbortWorld(VecGetSize(all, &size));
  const PetscScalar* data;
  PetscCallAbortWorld(VecGetArrayRead(all, &data));
  Vector out = Eigen::Map<const Vector>(data, size);
  PetscCallAbortWorld(VecRestoreArrayRead(all, &data));
  PetscCallAbortWorld(VecScatterDestroy(&scatter));
  PetscCallAbortWorld(VecDestroy(&all));
  return out;
}

template <typename ButcherTableType>
void testIntegratorConvergenceOrder(
    const TestcaseODE& testcase,
    double initial_dt,
    std::size_t lvls,
    TestMode mode,
    std::size_t expected_order) {
  ASSERT_FALSE(
      (!ButcherTableType::has_explicit_part) && testcase.nonlinear_part_force);
  ASSERT_FALSE(
      (ButcherTableType::has_implicit_part) && (mode == FullyNonlinear) &&
      testcase.nonlinear_part_force);
  const auto force = [](double, la::Vector& x) { x.zero(); };
  const auto non_linear_op = [&](const la::Vector& u, double t, la::Vector& f) {
    if ((mode == Splitted) && (!testcase.nonlinear_part_force)) {
      f.zero();
      return;
    }
    const Vector u_all = gatherAll(u);
    Vector tmp = (mode == Splitted) ? testcase.nonlinear_part_force(t, u_all)
                                    : testcase.force(t, u_all);
    for (std::size_t i = 0; i < testcase.dim; ++i) {
      f.setValue(i, -tmp[i]);
    }
    f.compress();
  };

  const PetscInt dim = testcase.dim;
  la::Vector u0({PETSC_DECIDE, dim});
  for (std::size_t i = 0; i < testcase.dim; ++i) {
    u0.setValue(i, testcase.solution(testcase.initial_time)[i]);
  }
  u0.compress();

  double initial_time = testcase.initial_time;
  double final_time = testcase.final_time;

  // matrices have the same row distribution as u0
  const auto [row_begin, row_end] = u0.getOwnershipRange();

  // build mass matrix
  la::SparseMatrix mass(PETSC_DECIDE, dim);
  for (PetscInt i = row_begin; i < row_end; ++i) {
    mass.insertValue(1.0, i, i);
  }

  // build linear of
  la::SparseMatrix linear_op(PETSC_DECIDE, dim);
  if (mode == Splitted) {
    for (PetscInt i = row_begin; i < row_end; ++i) {
      for (PetscInt j = 0; j < dim; ++j) {
        linear_op.insertValue(-testcase.linear_part_force(i, j), i, j);
      }
    }
  }

  mass.compress();
  linear_op.compress();

  double step_size = initial_dt;
  std::vector<double> errors;
  std::vector<double> dts;
  for (std::size_t lvl = 0; lvl < lvls; ++lvl) {
    using TimeIntegrator = TimeIntegratorDIRKIMEX<ButcherTableType>;
    std::unique_ptr<TimeIntegrator> solver;
    if constexpr (ButcherTableType::has_explicit_part) {
      solver = std::make_unique<TimeIntegrator>(
          initial_time, final_time, step_size, u0, mass, linear_op,
          non_linear_op, force);
    } else {
      ASSERT_FALSE(testcase.nonlinear_part_force);
      solver = std::make_unique<TimeIntegrator>(
          initial_time, final_time, step_size, u0, mass, linear_op, force);
    };

    while (solver->getTime() < final_time) {
      solver->step();
    }
    const auto& uh = solver->getSolution();
    const Vector ufin = testcase.solution(solver->getTime());
    const double err = (gatherAll(uh) - ufin).norm();
    errors.push_back(err);
    dts.push_back(step_size);
    step_size /= 2.0;
  }

  // compute and print estimated order
  std::cout << "Testcase: " << testcase.name << std::endl;
  for (size_t i = 1; i < errors.size(); ++i) {
    const double order =
        std::log(errors[i] / errors[i - 1]) / std::log(dts[i] / dts[i - 1]);
    std::cout << "    order: " << order << "\n";
    EXPECT_GT(order, expected_order - 0.1)
        << "Convergence does not match expected order for lvl " << i
        << " at test case " << testcase.name << std::endl;
  }
  EXPECT_LT(errors.back(), std::pow(0.5, expected_order * 2));
}

template <typename ButcherTableType>
void runAllTestcases(
    double initial_dt, std::size_t lvls, std::size_t expected_order) {
  for (const auto& testcase : internal::testcases) {
    if ((!ButcherTableType::has_explicit_part) &&
        testcase.nonlinear_part_force) {
      continue;
    }
    internal::testIntegratorConvergenceOrder<ButcherTableType>(
        testcase, initial_dt, lvls, internal::TestMode::Splitted,
        expected_order);
    if (!ButcherTableType::has_implicit_part) {
      internal::testIntegratorConvergenceOrder<ButcherTableType>(
          testcase, initial_dt, lvls, internal::TestMode::FullyNonlinear,
          expected_order);
    }
  }
}
}  // namespace internal

TEST(TimeIntegratorDAEIMEX, ForwardEulerIMEX) {
  const auto expected_order = 1;
  const double first_dt = 2.5e-3;
  const auto lvls = 5;
  internal::runAllTestcases<ForwardEulerIMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, HeunIMEX) {
  const auto expected_order = 2;
  const double first_dt = 1e-2;
  const auto lvls = 5;
  internal::runAllTestcases<HeunIMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, SSPRK3IMEX) {
  const auto expected_order = 3;
  const double first_dt = 1e-2;
  const auto lvls = 5;
  internal::runAllTestcases<SSPRK3IMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, RK4IMEX) {
  const auto expected_order = 4;
  const double first_dt = 1e-2;
  const auto lvls = 4;
  internal::runAllTestcases<RK4IMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, BackwardEulerIMEX) {
  const auto expected_order = 1;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<BackwardEulerIMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, CrankNicolsonIMEX) {
  const auto expected_order = 2;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<CrankNicolsonIMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, TRBDF2IMEX) {
  const auto expected_order = 2;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<TRBDF2IMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, LstableDIRKIMEX) {
  const auto expected_order = 3;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<LstableDIRKIMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, Miller3IMEX) {
  const auto expected_order = 3;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<Miller3IMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, LobattoIIICIMEX) {
  const auto expected_order = 4;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<LobattoIIICIMEX>(first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, CeschinoKunzmann3IMEX) {
  const auto expected_order = 3;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<CeschinoKunzmann3IMEX>(
      first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, CeschinoKunzmann4IMEX) {
  const auto expected_order = 4;
  const double first_dt = 5e-2;
  const auto lvls = 5;
  internal::runAllTestcases<CeschinoKunzmann4IMEX>(
      first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, ForwardBackwardEulerIMEX) {
  const auto expected_order = 1;
  const double first_dt = 1e-2;
  const auto lvls = 4;
  internal::testIntegratorConvergenceOrder<ForwardBackwardEulerIMEX>(
      internal::testcases[0], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<ForwardBackwardEulerIMEX>(
      internal::testcases[1], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<ForwardBackwardEulerIMEX>(
      internal::testcases[2], 2.5e-3, 3, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<ForwardBackwardEulerIMEX>(
      internal::testcases[3], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<ForwardBackwardEulerIMEX>(
      internal::testcases[4], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<ForwardBackwardEulerIMEX>(
      internal::testcases[5], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
}

TEST(TimeIntegratorDAEIMEX, ImplicitExplicitMidpointIMEX) {
  const auto expected_order = 2;
  const double first_dt = 1e-2;
  const auto lvls = 4;
  internal::runAllTestcases<ImplicitExplicitMidpointIMEX>(
      first_dt, lvls, expected_order);
}

TEST(TimeIntegratorDAEIMEX, AscherRuuthSpiteriLstable4IMEX) {
  const auto expected_order = 3;
  const double first_dt = 5e-2;
  const auto lvls = 4;
  internal::testIntegratorConvergenceOrder<AscherRuuthSpiteriLstable4IMEX>(
      internal::testcases[0], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<AscherRuuthSpiteriLstable4IMEX>(
      internal::testcases[1], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<AscherRuuthSpiteriLstable4IMEX>(
      internal::testcases[2], 5e-3, 3, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<AscherRuuthSpiteriLstable4IMEX>(
      internal::testcases[3], 2e-2, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<AscherRuuthSpiteriLstable4IMEX>(
      internal::testcases[4], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
  internal::testIntegratorConvergenceOrder<AscherRuuthSpiteriLstable4IMEX>(
      internal::testcases[5], first_dt, lvls, internal::TestMode::Splitted,
      expected_order);
}

}  // namespace timeintegration
}  // namespace vulpes
