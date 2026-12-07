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
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include "vulpes/timeintegration/cranknicolson_generalized.hpp"

#include <iostream>
#include <memory>
#include <utility>

#include "vulpes/utils/pcout.hpp"

namespace vulpes {
namespace timeintegration {

namespace {

// Wrap the force and the linearization in a single AssembleFunc (two loops on
// the cells)
CrankNicolsonGeneralized::AssembleFunc wrapAssembleFunc(
    const CrankNicolsonGeneralized::ForceFunc& force_func,
    const CrankNicolsonGeneralized::LinearizeFunc& linearize_func) {
  return [force_func, linearize_func](
             PetscScalar t_force, PetscScalar t_half, const la::Vector& u_star,
             const CrankNicolsonGeneralized::Terms& terms) {
    if (terms.force) {
      force_func(t_force, *terms.force);
    }
    if (terms.nl_matrix) {
      linearize_func(t_half, u_star, *terms.nl_matrix, *terms.nl_vector);
    }
  };
}

}  // namespace

CrankNicolsonGeneralized::CrankNicolsonGeneralized(
    real_t dt,
    real_t t0,
    real_t T,
    const la::SparseMatrix& lin_op,
    const la::SparseMatrix& mass,
    const la::Vector& u0,
    const AssembleFunc& assemble_func,
    bool nonlinear)
    : m_time_step(dt),
      m_initial_time(t0),
      m_time(t0),
      m_final_time(T),
      m_mass(mass),
      m_lin_op(lin_op),
      m_LHS0(mass, MAT_COPY_VALUES),
      m_RHS0(mass, MAT_COPY_VALUES),
      m_u(u0),
      m_u_old(u0),
      m_u_oold(u0),
      m_u_star(u0),
      m_u_prev(u0),
      m_f_1(u0.getLocAndGlobSize()),
      m_f_2(u0.getLocAndGlobSize()),
      m_forcing(u0.getLocAndGlobSize()),
      m_nl_vector(u0.getLocAndGlobSize()),
      m_tmp(u0.getLocAndGlobSize()),
      m_rhs(u0.getLocAndGlobSize()),
      m_assemble_func(assemble_func),
      m_nonlinear(nonlinear) {
  assembleStaticSystem();
}

CrankNicolsonGeneralized::CrankNicolsonGeneralized(
    real_t dt,
    real_t t0,
    real_t T,
    const la::SparseMatrix& lin_op,
    const la::SparseMatrix& mass,
    const la::Vector& u0,
    const ForceFunc& force_func,
    const LinearizeFunc& linearize_func)
    : CrankNicolsonGeneralized(
          dt,
          t0,
          T,
          lin_op,
          mass,
          u0,
          wrapAssembleFunc(force_func, linearize_func),
          static_cast<bool>(linearize_func)) {}

void CrankNicolsonGeneralized::assembleStaticSystem() {
  constexpr MatStructure pattern = DIFFERENT_NONZERO_PATTERN;

  // LHS0 = M + h A / 2, RHS0 = M - h A / 2
  m_LHS0.addScaledMatrix(m_lin_op, m_time_step * 0.5, pattern);
  m_RHS0.addScaledMatrix(m_lin_op, -m_time_step * 0.5, pattern);

  m_LHS0.compress();
  m_RHS0.compress();

  if (m_nonlinear) {
    m_LHS = std::make_unique<la::SparseMatrix>(m_LHS0, MAT_COPY_VALUES);
    m_nl_matrix =
        std::make_unique<la::SparseMatrix>(m_LHS0, MAT_DO_NOT_COPY_VALUES);
    // the nonlinear matrix must stay in the pattern of LHS0
    PetscCallAbortWorld(MatSetOption(
        m_nl_matrix->getPetscMatrix(), MAT_NEW_NONZERO_ALLOCATION_ERR,
        PETSC_TRUE));
  }

  m_f_new = &m_f_1;
  m_f_old = &m_f_2;

  assembleTerms(m_initial_time, m_initial_time, Terms{.force = m_f_old});
}

void CrankNicolsonGeneralized::setNearNullSpace(const la::Vector& v) {
  m_LHS0.setNearNullSpace(v);
  if (m_LHS) {
    m_LHS->setNearNullSpace(v);
  }
  m_solver_ready = false;
}

void CrankNicolsonGeneralized::setupSolver(const la::SparseMatrix& lhs) {
  if (!m_solver_ready) {
    // the types are set only once to keep the options given on getSolver()
    m_solver.setType(m_solver_type);
    m_solver.setPreconditioner(m_pc_type);
  }
  if (&lhs != &m_LHS0 && m_linear_preconditioner) {
    // the preconditioner matrix never changes: PETSc sets up the
    // preconditioner only the first time
    m_solver.setOperators(lhs, m_LHS0);
  } else {
    m_solver.setOperators(lhs);
  }
  m_solver_ready = true;
}

void CrankNicolsonGeneralized::assembleTerms(
    real_t t_force, real_t t_half, const Terms& terms) {
  if (terms.force) {
    terms.force->zero();
  }
  if (terms.nl_matrix) {
    terms.nl_matrix->zero();
    terms.nl_vector->zero();
  }
  m_assemble_func(t_force, t_half, m_u_star, terms);
  if (terms.force) {
    terms.force->compress();
  }
  if (terms.nl_matrix) {
    terms.nl_matrix->compress();
    terms.nl_vector->compress();
  }
}

void CrankNicolsonGeneralized::computeForcing() {
  // h / 2 (F_{n} + F_{n+1})
  m_forcing.copy(*m_f_new);
  m_forcing.add(1.0, *m_f_old);
  m_forcing.scale(m_time_step * 0.5);
}

void CrankNicolsonGeneralized::solveLinearized() {
  constexpr MatStructure pattern = SAME_NONZERO_PATTERN;

  // LHS = M + h (A + N*) / 2
  m_LHS->copy(m_LHS0, pattern);
  m_LHS->addScaledMatrix(*m_nl_matrix, m_time_step * 0.5, pattern);
  setupSolver(*m_LHS);

  // rhs = (M - h (A + N*) / 2) u_{n} + h/2 (F_{n} + F_{n+1}) + h g*
  m_RHS0.vmult(m_u_old, m_rhs);
  m_nl_matrix->vmult(m_u_old, m_tmp);
  m_rhs.add(-m_time_step * 0.5, m_tmp);
  m_rhs.add(1.0, m_forcing);
  m_rhs.add(m_time_step, m_nl_vector);

  m_solver.solve(m_rhs, m_u);
}

void CrankNicolsonGeneralized::step() {
  pcout << " - [CrankNicolsonGeneralized] Time: " << m_time << std::endl;
  m_iter++;
  const auto next_time = m_initial_time + m_iter * m_time_step;
  const auto t_half = m_time + 0.5 * m_time_step;

  if (!m_nonlinear) {
    // linear problem: the LHS never changes
    m_u_star.copy(m_u_old);
    assembleTerms(next_time, t_half, Terms{.force = m_f_new});
    computeForcing();
    if (!m_solver_ready) {
      setupSolver(m_LHS0);
    }
    m_RHS0.vmult(m_u_old, m_rhs);
    m_rhs.add(1.0, m_forcing);
    m_solver.solve(m_rhs, m_u);
  } else {
    // Adams-Bashforth extrapolation of u at t_{n+1/2}
    m_u_star.copy(m_u_old);
    m_u_star.scale(1.5);
    m_u_star.add(-0.5, m_u_oold);
    // F_{n+1}, N* and g* in a single call
    assembleTerms(
        next_time, t_half,
        Terms{
            .force = m_f_new,
            .nl_matrix = m_nl_matrix.get(),
            .nl_vector = &m_nl_vector});
    computeForcing();
    solveLinearized();

    // Picard iterations with u* = (u_{n} + u_{n+1}^k) / 2, the forcing term
    // does not change
    m_picard_iterations = 0;
    while (m_picard_iterations < m_max_picard_iterations) {
      m_u_prev.copy(m_u);
      m_u_star.copy(m_u_old);
      m_u_star.add(1.0, m_u);
      m_u_star.scale(0.5);
      assembleTerms(
          next_time, t_half,
          Terms{.nl_matrix = m_nl_matrix.get(), .nl_vector = &m_nl_vector});
      solveLinearized();
      m_picard_iterations++;

      m_u_prev.add(-1.0, m_u);
      if (m_u_prev.norm2() <= m_picard_tolerance * m_u.norm2()) {
        break;
      }
    }
    if (m_max_picard_iterations > 0) {
      pcout << "   Picard iterations: " << m_picard_iterations << std::endl;
    }
  }

  m_u_oold.copy(m_u_old);
  m_u_old.copy(m_u);
  std::swap(m_f_new, m_f_old);
  m_time = next_time;
}

}  // namespace timeintegration
}  // namespace vulpes
