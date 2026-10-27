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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_TIMEINTEGRATION_DAE_IMEX_HPP_
#define VULPES_TIMEINTEGRATION_DAE_IMEX_HPP_

#include <limits>
#include <vector>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace timeintegration {

/**
 * @brief Runge-Kutta solver for M du/dt + L u + N(u) = F(t). L is implicit
 * when the Butcher table has an implicit part, N is always explicit.
 * Default linear solver: PrecondOnly + LU (see getSolver()).
 */
template <typename ButcherTableType>
class TimeIntegratorDIRKIMEX {
  static inline constexpr std::size_t n_stages = ButcherTableType::n_stages;
  static constexpr bool FSAL =
      (ButcherTableType::c.back() == 1.0) &&
      (ButcherTableType::A_ex.back() == ButcherTableType::b_ex) &&
      (ButcherTableType::A_im.back() == ButcherTableType::b_im);

 public:
  using real_t = PetscScalar;

  using NonlinearPartFunc =
      std::function<void(const la::Vector&, real_t, la::Vector&)>;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;

  TimeIntegratorDIRKIMEX(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const la::Vector& initial_condition,
      const la::SparseMatrix& mass_matrix,
      const la::SparseMatrix& linear_op,
      const NonlinearPartFunc& non_linear_op,
      const ForceFunc& force_func)
      : m_initial_time(initial_time),
        m_final_time(final_time),
        m_step_size(step_size),
        m_time(m_initial_time),
        m_solution(initial_condition),
        m_mass_matrix(mass_matrix),
        m_linear_op(linear_op),
        m_non_linear_op(non_linear_op),
        m_force_func(force_func),
        m_force_eval(initial_condition.getLocAndGlobSize()),
        m_stage_sol(initial_condition.getLocAndGlobSize()),
        m_internal_stages_sum_im(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_ex(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_im(initial_condition.getLocAndGlobSize()),
        m_non_linear_stage_eval(initial_condition.getLocAndGlobSize()),
        m_tmp(initial_condition.getLocAndGlobSize()),
        m_stage_operator(mass_matrix, MAT_COPY_VALUES) {
    static_assert(ButcherTableType::has_explicit_part);
    initialize();
  }

  TimeIntegratorDIRKIMEX(
      real_t initial_time,
      real_t final_time,
      real_t step_size,
      const la::Vector& initial_condition,
      const la::SparseMatrix& mass_matrix,
      const la::SparseMatrix& linear_op,
      const ForceFunc& force_func)
      : m_initial_time(initial_time),
        m_final_time(final_time),
        m_step_size(step_size),
        m_time(m_initial_time),
        m_solution(initial_condition),
        m_mass_matrix(mass_matrix),
        m_linear_op(linear_op),
        m_non_linear_op(nullptr),
        m_force_func(force_func),
        m_force_eval(initial_condition.getLocAndGlobSize()),
        m_stage_sol(initial_condition.getLocAndGlobSize()),
        m_internal_stages_sum_im(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_ex(initial_condition.getLocAndGlobSize()),
        m_stage_rhs_im(initial_condition.getLocAndGlobSize()),
        m_non_linear_stage_eval(initial_condition.getLocAndGlobSize()),
        m_tmp(initial_condition.getLocAndGlobSize()),
        m_stage_operator(mass_matrix, MAT_COPY_VALUES) {
    initialize();
  }

  void step() {
    const std::size_t first_stage = prepareFSAL();
    for (std::size_t i = first_stage; i < n_stages; ++i) {
      const double stage_time = m_time + c[i] * m_step_size;
      m_force_func(stage_time, m_force_eval);

      // U_i = U_{n-1} + \sum a_{ij}_{ex} h K_j + \sum \hat{a}_{ij}_{im} h
      // \hat{K}_j
      m_stage_sol.copy(m_solution);
      if constexpr (ButcherTableType::has_explicit_part) {
        for (std::size_t j = 0; j < i; ++j) {
          m_stage_sol.add(m_step_size * A_ex[i][j], m_internal_stages_ex[j]);
        }
      }

      // compute U* (in stage_sol; stage_sol now holds U_i)
      // (M + h a_ii L) U* = h a_ii F + M U_i [implicit]
      // M U* = M U_i [explicit] -> nothing to do
      if constexpr (ButcherTableType::has_implicit_part) {
        // U_i = U_{n-1} + \sum a_{ij} h K_j + \sum \hat{a}_{ij} h \hat{K}_j
        for (std::size_t j = 0; j < i; ++j) {
          m_stage_sol.add(m_step_size * A_im[i][j], m_internal_stages_im[j]);
        }

        if (A_im[i][i] != 0.0) {
          // tmp = M U_i
          m_mass_matrix.vmult(m_stage_sol, m_tmp);
          // tmp += h a_ii F
          m_tmp.add(m_step_size * A_im[i][i], m_force_eval);
          // stage_operator = (M + h a_ii L)
          m_stage_operator.copy(m_mass_matrix, SUBSET_NONZERO_PATTERN);
          m_stage_operator.addScaledMatrix(
              m_linear_op, m_step_size * A_im[i][i], SUBSET_NONZERO_PATTERN);
          // Solve: (M + h a_ii L) U* = h a_ii F + M U_i
          // TODO: this is actually a PETSc bug
          // diff --git a/src/mat/impls/aij/seq/inode.c
          // b/src/mat/impls/aij/seq/inode.c index 34eb9f1b7f7..0081e76c64b
          // 100644
          // --- a/src/mat/impls/aij/seq/inode.c
          // +++ b/src/mat/impls/aij/seq/inode.c
          // @@ -1385,7 +1385,7 @@ PetscErrorCode
          // MatLUFactorNumeric_SeqAIJ_Inode(Mat B, Mat A, const MatFactorInfo
          //          nz    = ai[r[i] + 1] - ai[r[i]];
          //          ajtmp = aj + ai[r[i]];
          //          v1    = aa + ai[r[i]];
          // -        v2    = aa + ai[r[i] + 1];
          // +        v2    = aa + ai[r[i + 1]];
          //          for (j = 0; j < nz; j++) {
          //            col        = ics[ajtmp[j]];
          //            rtmp1[col] = v1[j];
          la::SparseMatrix stage_op(m_stage_operator, MAT_COPY_VALUES);
          m_solver.setOperators(stage_op);
          m_solver.solve(m_tmp, m_stage_sol);
        }
      }

      // compute the rhs
      // rhs [explicit] = N(U_i)
      if (m_non_linear_op) {
        m_non_linear_op(m_stage_sol, stage_time, m_stage_rhs_ex);
      } else {
        m_stage_rhs_ex.zero();
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        // rhs [implicit] = L U_i
        m_linear_op.vmult(m_stage_sol, m_stage_rhs_im);
        // rhs [implicit] = F - L U_i
        m_stage_rhs_im.addScaled(-1.0, m_force_eval);
        // rhs [explicit] = -N(U_i)
        m_stage_rhs_ex.scale(-1.0);
      } else {
        // rhs = N(U_i) + L U_i
        m_linear_op.vmultAdd(m_stage_sol, m_stage_rhs_ex, m_stage_rhs_ex);
        // rhs = F - N(U_i) - L U_i
        m_stage_rhs_ex.addScaled(-1.0, m_force_eval);
      }

      // Solve for new internal stages explicit/implicit
      if constexpr (ButcherTableType::has_explicit_part) {
        m_solver.setOperators(m_mass_matrix);
        m_solver.solve(m_stage_rhs_ex, m_internal_stages_ex[i]);
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        m_solver.setOperators(m_mass_matrix);
        m_solver.solve(m_stage_rhs_im, m_internal_stages_im[i]);
      }
    }

    // Update the solution
    for (std::size_t i = 0; i < n_stages; ++i) {
      if constexpr (ButcherTableType::has_explicit_part) {
        m_solution.add(m_step_size * b_ex[i], m_internal_stages_ex[i]);
      }
      if constexpr (ButcherTableType::has_implicit_part) {
        m_solution.add(m_step_size * b_im[i], m_internal_stages_im[i]);
      }
    }

    // Update the time
    m_step++;
    m_time = m_initial_time + m_step_size * m_step;
  }
  auto& getSolver() { return m_solver; }
  const auto& getSolver() const { return m_solver; }
  const la::Vector& getSolution() const { return m_solution; };
  real_t getTime() const { return m_time; };

 protected:
  void initialize() {
    if constexpr (ButcherTableType::has_explicit_part) {
      for (std::size_t i = 0; i < n_stages; ++i) {
        m_internal_stages_ex.emplace_back(m_solution.getLocAndGlobSize());
      }
    }
    if constexpr (ButcherTableType::has_implicit_part) {
      for (std::size_t i = 0; i < n_stages; ++i) {
        m_internal_stages_im.emplace_back(m_solution.getLocAndGlobSize());
      }
    }
    m_solver.setType(la::LinearSolver::PrecondOnly);
    m_solver.setPreconditioner(la::LinearSolver::LU);

    if (ButcherTableType::has_implicit_part) {
      // prepare the non-zero sparsity pattern
      m_stage_operator.addScaledMatrix(
          m_linear_op, std::numeric_limits<double>::infinity(),
          DIFFERENT_NONZERO_PATTERN);
    }
  }

  std::size_t prepareFSAL() {
    std::size_t first_stage = 0;
    if constexpr (FSAL) {
      if (m_step > 0) {
        first_stage = 1;
        if constexpr (ButcherTableType::has_explicit_part) {
          m_internal_stages_ex[0].copy(m_internal_stages_ex.back());
        }
        if constexpr (ButcherTableType::has_implicit_part) {
          m_internal_stages_im[0].copy(m_internal_stages_im.back());
        }
      }
    }
    return first_stage;
  }
  // state - time
  real_t m_initial_time;
  real_t m_final_time;
  real_t m_step_size;
  real_t m_time;
  std::size_t m_step = 0;
  la::Vector m_solution;

  // operators
  const la::SparseMatrix& m_mass_matrix;
  const la::SparseMatrix& m_linear_op;
  const NonlinearPartFunc m_non_linear_op;
  const ForceFunc m_force_func;

  la::LinearSolver m_solver;

  // temporary objects
  std::vector<la::Vector> m_internal_stages_ex;
  std::vector<la::Vector> m_internal_stages_im;
  la::Vector m_force_eval;
  la::Vector m_stage_sol;
  la::Vector m_internal_stages_sum_im;
  la::Vector m_stage_rhs_ex;
  la::Vector m_stage_rhs_im;
  la::Vector m_non_linear_stage_eval;

  la::Vector m_tmp;
  // (M + h a_ii L)
  la::SparseMatrix m_stage_operator;

  static constexpr auto& A_ex = ButcherTableType::A_ex;
  static constexpr auto& b_ex = ButcherTableType::b_ex;
  static constexpr auto& A_im = ButcherTableType::A_im;
  static constexpr auto& b_im = ButcherTableType::b_im;
  static constexpr auto& c = ButcherTableType::c;
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_TIMEINTEGRATION_DAE_IMEX_HPP_
