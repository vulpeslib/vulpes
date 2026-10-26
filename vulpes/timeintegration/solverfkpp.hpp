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
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#ifndef VULPES_TIMEINTEGRATION_SOLVERFKPP_HPP_
#define VULPES_TIMEINTEGRATION_SOLVERFKPP_HPP_
#include <memory>

#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace timeintegration {

class CrankNicolsonSolverFK {
 public:
  using real_t = PetscScalar;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;

  CrankNicolsonSolverFK(
      real_t time_step,
      real_t initial_time,
      real_t final_time,
      const la::SparseMatrix& lin_op,
      const la::SparseMatrix& mass,
      const la::SparseMatrix& reaction,
      const la::Vector& u0,
      const ForceFunc& force_func);

  void step(const la::SparseMatrix& nl_quadratic);
  auto& getSolver() { return m_solver; }
  const la::Vector& getSolution() const { return m_u; };
  const la::Vector& getUstar() const { return m_u_star; };
  real_t time() const { return m_time; }
  real_t finalTime() const { return m_final_time; }

 private:
  void assembleStaticSystem();

  real_t m_initial_time;
  real_t m_time_step;
  real_t m_final_time;
  real_t m_time;
  PetscInt m_iter = 0;

  const la::SparseMatrix& m_mass;
  const la::SparseMatrix& m_lin_op;
  const la::SparseMatrix& m_reaction;

  la::SparseMatrix m_LHS;
  la::SparseMatrix m_RHS;
  la::Vector m_u_oold;
  la::Vector m_u_old;
  la::Vector m_u_star;
  la::Vector m_u;
  la::Vector* m_f_old = nullptr;
  la::Vector* m_f_new = nullptr;
  la::Vector m_f_1;
  la::Vector m_f_2;
  la::Vector m_rhs;
  la::LinearSolver m_solver;

  const ForceFunc m_force_func;
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_TIMEINTEGRATION_SOLVERFKPP_HPP_
