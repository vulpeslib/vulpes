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

// Author: Francesco Carlo Genito <francescocarlo.genito@mail.polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#ifndef VULPES_TIMEINTEGRATION_CRANKNICOLSON_HPP_
#define VULPES_TIMEINTEGRATION_CRANKNICOLSON_HPP_

#include <functional>
#include <memory>

#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/pcout.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace timeintegration {

/**
 * @brief Crank-Nicolson solver for M du/dt + L u = F(t), where L is lin_op.
 * Default linear solver: PrecondOnly + LU (see getSolver()).
 */
class CrankNicolsonSolver {
 public:
  using real_t = PetscScalar;
  using ForceFunc = std::function<void(real_t, la::Vector&)>;

  CrankNicolsonSolver(
      real_t time_step,
      real_t initial_time,
      real_t final_time,
      const la::SparseMatrix& lin_op,
      const la::SparseMatrix& mass,
      const la::Vector& u0,
      const ForceFunc& force_func);

  void step();
  auto& getSolver() { return m_solver; }
  const la::Vector& getSolution() const { return m_u; };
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

  la::SparseMatrix m_LHS;
  la::SparseMatrix m_RHS;
  la::Vector m_u_old;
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

#endif  // VULPES_TIMEINTEGRATION_CRANKNICOLSON_HPP_
